// Global variables
let selectedFile = null;
let currentResults = null;

// DOM elements
const fileInput = document.getElementById('fileInput');
const uploadArea = document.getElementById('uploadArea');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const runAnalysisBtn = document.getElementById('runAnalysis');
const resetFormBtn = document.getElementById('resetForm');
const errorAlert = document.getElementById('errorAlert');
const errorMessage = document.getElementById('errorMessage');
const loadingCard = document.getElementById('loadingCard');
const resultsContainer = document.getElementById('resultsContainer');

// Algorithm selection
const algorithmSelect = document.getElementById('algorithmSelect');

// Parameter sliders
const alphaSlider = document.getElementById('alphaSlider');
const betaSlider = document.getElementById('betaSlider');
const gammaSlider = document.getElementById('gammaSlider');
const mSlider = document.getElementById('mSlider');
const iterSlider = document.getElementById('iterSlider');

// Value displays
const alphaValue = document.getElementById('alphaValue');
const betaValue = document.getElementById('betaValue');
const gammaValue = document.getElementById('gammaValue');
const mValue = document.getElementById('mValue');
const iterValue = document.getElementById('iterValue');
const totalWeight = document.getElementById('totalWeight');
const weightWarning = document.getElementById('weightWarning');

// Tab elements
const tabButtons = document.querySelectorAll('.tab-button');
const tabPanes = document.querySelectorAll('.tab-pane');

// Initialize event listeners
document.addEventListener('DOMContentLoaded', function() {
    initializeEventListeners();
    updateParameterDisplays();
});

function initializeEventListeners() {
    // File upload events
    uploadArea.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('drop', handleDrop);
    fileInput.addEventListener('change', handleFileSelect);

    // Algorithm selection event
    algorithmSelect.addEventListener('change', updateAlgorithmDescription);

    // Parameter slider events
    alphaSlider.addEventListener('input', updateParameterDisplays);
    betaSlider.addEventListener('input', updateParameterDisplays);
    gammaSlider.addEventListener('input', updateParameterDisplays);
    mSlider.addEventListener('input', updateParameterDisplays);
    iterSlider.addEventListener('input', updateParameterDisplays);

    // Button events
    runAnalysisBtn.addEventListener('click', runAnalysis);
    resetFormBtn.addEventListener('click', resetForm);

    // Tab events
    tabButtons.forEach(button => {
        button.addEventListener('click', () => switchTab(button.dataset.tab));
    });
}

function updateAlgorithmDescription() {
    const algorithm = algorithmSelect.value;
    const descriptions = {
        'fuzzy_cmeans': 'Uses fuzzy clustering to assign SCUs to salesmen based on membership degrees. Iteratively optimizes centroids and assignments.',
        'genetic': 'Employs genetic algorithm with crossover, mutation, and selection to evolve optimal territory assignments over generations.',
        'fuzzy_genetic_combined': 'Combines fuzzy C-means membership guidance with genetic algorithm optimization for enhanced territory assignment.'
    };
    
    const descriptionElement = document.getElementById('algorithmDescription');
    if (descriptionElement) {
        descriptionElement.textContent = descriptions[algorithm] || '';
    }
}

function handleDragOver(e) {
    e.preventDefault();
    uploadArea.style.borderColor = '#667eea';
    uploadArea.style.background = '#f0f4ff';
}

function handleDrop(e) {
    e.preventDefault();
    uploadArea.style.borderColor = '#d1d5db';
    uploadArea.style.background = '#f9fafb';
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelect({ target: { files: files } });
    }
}

function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file && file.name.endsWith('.xlsx')) {
        selectedFile = file;
        fileName.textContent = file.name;
        fileInfo.style.display = 'flex';
        runAnalysisBtn.disabled = false;
        hideError();
    } else {
        showError('Please select a valid Excel (.xlsx) file');
        selectedFile = null;
        fileInfo.style.display = 'none';
        runAnalysisBtn.disabled = true;
    }
}

function updateParameterDisplays() {
    const alpha = parseFloat(alphaSlider.value);
    const beta = parseFloat(betaSlider.value);
    const gamma = parseFloat(gammaSlider.value);
    const m = parseFloat(mSlider.value);
    const iter = parseInt(iterSlider.value);

    alphaValue.textContent = alpha.toFixed(2);
    betaValue.textContent = beta.toFixed(2);
    gammaValue.textContent = gamma.toFixed(2);
    mValue.textContent = m.toFixed(1);
    iterValue.textContent = iter;

    const total = alpha + beta + gamma;
    totalWeight.textContent = total.toFixed(2);
    
    if (Math.abs(total - 1.0) > 0.01) {
        weightWarning.style.display = 'inline';
    } else {
        weightWarning.style.display = 'none';
    }
}

async function runAnalysis() {
    if (!selectedFile) {
        showError('Please select a file first');
        return;
    }

    showLoading();
    hideError();
    hideResults();

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('algorithm', algorithmSelect.value);
    formData.append('alpha', alphaSlider.value);
    formData.append('beta', betaSlider.value);
    formData.append('gamma', gammaSlider.value);
    formData.append('m', mSlider.value);
    formData.append('max_iterations', iterSlider.value);

    try {
        const response = await fetch('http://localhost:8000/process/', {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || 'Processing failed');
        }

        const data = await response.json();
        currentResults = data;
        displayResults(data);
        
    } catch (err) {
        showError(err.message);
    } finally {
        hideLoading();
    }
}

function displayResults(data) {
    // Display algorithm used
    displayAlgorithmUsed(data.algorithm);
    
    // Display summary statistics
    displaySummaryStats(data.summary);
    displayParameters(data.parameters);
    
    // Display plots
    displayPlots(data.plots);
    
    // Display assignments table
    displayAssignments(data.sample_assignments);
    
    // Display distribution
    displayDistribution(data.assignment_distribution);
    displayCentroids(data.updated_salesman_centroids);
    
    showResults();
}

function displayAlgorithmUsed(algorithm) {
    const algorithmNames = {
        'fuzzy_cmeans': 'Fuzzy C-Means',
        'genetic': 'Genetic Algorithm',
        'fuzzy_genetic_combined': 'Fuzzy-Genetic Combined'
    };
    
    const algorithmUsedElement = document.getElementById('algorithmUsed');
    if (algorithmUsedElement) {
        algorithmUsedElement.textContent = algorithmNames[algorithm] || algorithm;
    }
}

function displaySummaryStats(summary) {
    const statsGrid = document.getElementById('statsGrid');
    statsGrid.innerHTML = '';

    const stats = [
        { label: 'Total SCUs', value: summary.total_scus },
        { label: 'Total Salesmen', value: summary.total_salesmen },
        { label: 'Avg SCUs/Salesman', value: summary.avg_scu_per_salesman.toFixed(1) },
        { label: 'Avg Distance (km)', value: summary.avg_distance.toFixed(2) },
        { label: 'Avg Workload', value: summary.avg_workload.toFixed(2) },
        { label: 'Objective Function', value: summary.objective_function.toFixed(4) }
    ];

    stats.forEach(stat => {
        const statItem = document.createElement('div');
        statItem.className = 'stat-item';
        statItem.innerHTML = `
            <div class="stat-label">${stat.label}</div>
            <div class="stat-value">${stat.value}</div>
        `;
        statsGrid.appendChild(statItem);
    });
}

function displayParameters(parameters) {
    const paramsGrid = document.getElementById('paramsGrid');
    paramsGrid.innerHTML = '';

    const params = [
        { label: 'Alpha', value: parameters.alpha },
        { label: 'Beta', value: parameters.beta },
        { label: 'Gamma', value: parameters.gamma },
        { label: 'Fuzziness (m)', value: parameters.m },
        { label: 'Max Iterations', value: parameters.max_iterations }
    ];

    params.forEach(param => {
        const paramItem = document.createElement('div');
        paramItem.className = 'param-item';
        paramItem.innerHTML = `
            <div class="param-label">${param.label}</div>
            <div class="param-value">${param.value}</div>
        `;
        paramsGrid.appendChild(paramItem);
    });
}

function displayPlots(plots) {
    const plotsContainer = document.getElementById('plotsContainer');
    plotsContainer.innerHTML = '';

    if (!plots || Object.keys(plots).length === 0) {
        plotsContainer.innerHTML = `
            <div class="card">
                <div class="card-content">
                    <div style="text-align: center; padding: 40px; color: #6b7280;">
                        <i class="fas fa-image" style="font-size: 3rem; margin-bottom: 15px; opacity: 0.5;"></i>
                        <p>No plots available</p>
                    </div>
                </div>
            </div>
        `;
        return;
    }

    Object.entries(plots).forEach(([plotKey, plotData]) => {
        const plotCard = document.createElement('div');
        plotCard.className = 'card plot-card';
        plotCard.innerHTML = `
            <div class="card-header">
                <h3><i class="fas fa-chart-line"></i> ${plotData.title}</h3>
            </div>
            <div class="card-content">
                <img src="data:image/png;base64,${plotData.image}" 
                     alt="${plotData.title}" 
                     class="plot-image">
            </div>
        `;
        plotsContainer.appendChild(plotCard);
    });
}

function displayAssignments(assignments) {
    const tableBody = document.querySelector('#assignmentsTable tbody');
    tableBody.innerHTML = '';

    assignments.forEach((assignment, index) => {
        const row = document.createElement('tr');
        row.innerHTML = `
            <td>${index + 1}</td>
            <td style="font-weight: 500;">${assignment.salesman}</td>
            <td>${assignment.Distance_to_Assigned_Salesman ? assignment.Distance_to_Assigned_Salesman.toFixed(2) : 'N/A'}</td>
            <td>${assignment.workload}</td>
            <td>${assignment['Sales at once']}</td>
        `;
        tableBody.appendChild(row);
    });
}

function displayDistribution(distribution) {
    const distributionList = document.getElementById('distributionList');
    distributionList.innerHTML = '';

    Object.entries(distribution).forEach(([salesman, count]) => {
        const item = document.createElement('div');
        item.className = 'distribution-item';
        item.innerHTML = `
            <span class="distribution-salesman">${salesman}</span>
            <span class="distribution-count">${count} SCUs</span>
        `;
        distributionList.appendChild(item);
    });
}

function displayCentroids(centroids) {
    const tableBody = document.querySelector('#centroidsTable tbody');
    tableBody.innerHTML = '';

    centroids.forEach(centroid => {
        const row = document.createElement('tr');
        row.innerHTML = `
            <td style="font-weight: 500;">${centroid.Salesman}</td>
            <td>${centroid.lat ? centroid.lat.toFixed(6) : 'N/A'}</td>
            <td>${centroid.long ? centroid.long.toFixed(6) : 'N/A'}</td>
            <td>${centroid.avg_sales ? centroid.avg_sales.toFixed(2) : 'N/A'}</td>
            <td>${centroid.avg_workload ? centroid.avg_workload.toFixed(2) : 'N/A'}</td>
        `;
        tableBody.appendChild(row);
    });
}

function switchTab(tabName) {
    // Update tab buttons
    tabButtons.forEach(button => {
        button.classList.remove('active');
        if (button.dataset.tab === tabName) {
            button.classList.add('active');
        }
    });

    // Update tab panes
    tabPanes.forEach(pane => {
        pane.classList.remove('active');
        if (pane.id === tabName + 'Tab') {
            pane.classList.add('active');
        }
    });
}

function resetForm() {
    selectedFile = null;
    currentResults = null;
    
    fileInput.value = '';
    fileInfo.style.display = 'none';
    runAnalysisBtn.disabled = true;
    
    alphaSlider.value = 0.6;
    betaSlider.value = 0.2;
    gammaSlider.value = 0.2;
    mSlider.value = 2.0;
    iterSlider.value = 50;
    
    updateParameterDisplays();
    hideError();
    hideLoading();
    hideResults();
    
    // Switch back to summary tab
    switchTab('summary');
}

function showError(message) {
    errorMessage.textContent = message;
    errorAlert.style.display = 'flex';
}

function hideError() {
    errorAlert.style.display = 'none';
}

function showLoading() {
    loadingCard.style.display = 'block';
}

function hideLoading() {
    loadingCard.style.display = 'none';
}

function showResults() {
    resultsContainer.style.display = 'block';
}

function hideResults() {
    resultsContainer.style.display = 'none';
}

