/*
Dashboard controller for the live IDS demo.

Responsibilities:
- poll the Blue Team API for the latest scored events
- deduplicate events that were already rendered
- update top-line metrics and the scrolling event feed
- plot reconstruction error over time so anomaly spikes are immediately visible
*/
const API_URL = 'http://127.0.0.1:8000/events';
let lastEventId = null;

// Chart setup.
// The rest of the dashboard still works even if Chart.js is missing, which keeps the
// feed/metrics portion usable during partial frontend failures.
let reconChart = null;
const chartCanvas = document.getElementById('reconChart');

if (window.Chart && chartCanvas) {
    const ctx = chartCanvas.getContext('2d');
    Chart.defaults.color = '#94a3b8';
    Chart.defaults.font.family = "'JetBrains Mono', monospace";

    reconChart = new Chart(ctx, {
        type: 'scatter',
        data: {
            // Two datasets make the attack/benign split visually obvious without needing
            // a more complicated legend or post-processing step.
            datasets: [{
                label: 'Benign',
                data: [],
                backgroundColor: 'rgba(14, 165, 233, 0.7)',
                borderColor: '#0ea5e9',
                pointRadius: 3
            }, {
                label: 'Attack (Anomaly)',
                data: [],
                backgroundColor: 'rgba(239, 68, 68, 0.9)',
                borderColor: '#ef4444',
                pointRadius: 5,
                pointHoverRadius: 8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 0 },
            scales: {
                x: {
                    type: 'linear',
                    position: 'bottom',
                    title: { display: true, text: 'Time (Event Sequence)' },
                    grid: { color: 'rgba(255,255,255,0.05)' }
                },
                y: {
                    title: { display: true, text: 'Reconstruction Error (MSE)' },
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    beginAtZero: true
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
} else {
    console.warn('Chart.js unavailable; dashboard feed and metrics will still work.');
}

let eventCount = 0;
let threatCount = 0;
let processedEventIds = new Set();
let timeIndex = 0;

async function fetchEvents() {
    try {
        // The backend returns a recent in-memory buffer, not just deltas. The client
        // therefore treats each poll as a snapshot and deduplicates on its own.
        const response = await fetch(API_URL);
        const data = await response.json();
        const events = data.events || [];
        
        if (events.length > 0) {
            // Threshold comes from the detector metadata. Showing it next to the chart
            // helps viewers interpret whether current MSE values are near the cutoff.
            const threshold = Number(events[0].recon_threshold);
            document.getElementById('val-threshold').textContent = Number.isFinite(threshold)
                ? threshold.toFixed(4)
                : 'N/A';
            processNewEvents(events);
        }
    } catch (err) {
        console.error("Error fetching events:", err);
    }
}

function processNewEvents(events) {
    let newEvents = events.filter(e => !processedEventIds.has(e.event_id));
    if (newEvents.length === 0) return;

    const feedList = document.getElementById('event-feed');
    
    newEvents.forEach(e => {
        // Track IDs first so re-polls do not render duplicates when the backend returns
        // the same recent history again.
        processedEventIds.add(e.event_id);
        eventCount++;
        if (e.pred_is_attack) threatCount++;
        
        // Update chart using a simple synthetic x-axis (event sequence number). This
        // avoids timestamp parsing edge cases and is enough to show trend evolution.
        const mse = e.recon_mse;
        timeIndex++;

        if (reconChart) {
            if (e.pred_is_attack) {
                reconChart.data.datasets[1].data.push({ x: timeIndex, y: mse });
            } else {
                // Benign traffic can be much more common than attacks. Downsampling some
                // normal points keeps the chart readable while still showing the trend.
                if (timeIndex % 2 === 0 || mse > (e.recon_threshold * 0.5)) {
                    reconChart.data.datasets[0].data.push({ x: timeIndex, y: mse });
                }
            }

            // Keep chart data bounded so long-running demos do not accumulate thousands
            // of points and slow down browser rendering.
            if (reconChart.data.datasets[0].data.length > 100) reconChart.data.datasets[0].data.shift();
            if (reconChart.data.datasets[1].data.length > 50) reconChart.data.datasets[1].data.shift();
        }

        // Update the textual feed shown beside the chart.
        const row = document.createElement('div');
        row.className = `event-row ${e.pred_is_attack ? 'attack' : 'benign'}`;
        
        const timeStr = e.timestamp.split('T')[1]?.split('.')[0] || new Date().toLocaleTimeString();
        const scId = e.scenario_id || 'unknown';
        const mseStr = e.recon_mse.toFixed(4);
        const riskStr = e.risk_score ? e.risk_score.toFixed(2) : '-';
        
        const statusHtml = e.pred_is_attack 
            ? `<span class="badge danger">THREAT</span>`
            : `<span class="badge safe">CLEAN</span>`;

        row.innerHTML = `
            <span>${timeStr}</span>
            <span>${scId}</span>
            <span>${mseStr}</span>
            <span>${riskStr}</span>
            <span>${statusHtml}</span>
        `;
        
        feedList.insertBefore(row, feedList.firstChild);
        
        // Limit feed size for the same reason as the chart: bounded DOM size keeps the
        // dashboard responsive during repeated polling.
        while (feedList.children.length > 50) {
            feedList.removeChild(feedList.lastChild);
        }
    });

    if (reconChart) {
        reconChart.update();
    }

    // Update top-level counters after processing the current batch.
    document.getElementById('val-total').textContent = eventCount.toLocaleString();
    document.getElementById('val-threats').textContent = threatCount.toLocaleString();
    
    const anomalyRate = (eventCount > 0) ? ((threatCount / eventCount) * 100).toFixed(1) : 0;
    document.getElementById('val-anomaly-rate').textContent = `${anomalyRate}%`;
    
    // Dynamic health is a presentation metric, not a scientific score. It is derived
    // from the observed threat rate so the UI communicates "system under pressure"
    // visually even to non-technical viewers.
    const recentThreatRate = threatCount / Math.max(1, eventCount);
    let health = 100 - (recentThreatRate * 100);
    if (health < 0) health = 0;
    
    const healthEl = document.getElementById('val-health');
    healthEl.textContent = `${health.toFixed(0)}%`;
    
    if (health < 50) {
        healthEl.style.color = 'var(--accent-red)';
    } else if (health < 80) {
        healthEl.style.color = 'var(--accent-purple)';
    } else {
        healthEl.style.color = 'var(--accent-green)';
    }
}

// Poll every 500ms
setInterval(fetchEvents, 500);
