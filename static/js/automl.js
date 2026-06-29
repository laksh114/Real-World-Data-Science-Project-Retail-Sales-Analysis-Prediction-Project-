/**
 * InsightAI AutoML & Prediction Controllers
 */

function initAutoMLConfig() {
    const targetSelect = document.getElementById('target_column');
    const toggleFeaturesBtn = document.getElementById('toggle-all-features');
    const startBtn = document.getElementById('start-automl-btn');
    const form = document.getElementById('automl-form');
    
    if (!form || !startBtn) return;

    // Handle Task Type radios change: show relevant algorithms
    const taskRadios = document.getElementsByName('task_type');
    const updateAlgVisibility = () => {
        let activeTask = 'classification';
        for (const radio of taskRadios) {
            if (radio.checked) {
                activeTask = radio.value;
                break;
            }
        }
        
        // Toggle algorithm checkbox groups
        const classAlgs = document.querySelectorAll('.alg-optionclassification');
        const regAlgs = document.querySelectorAll('.alg-optionregression');
        
        if (activeTask === 'classification') {
            classAlgs.forEach(el => el.classList.remove('d-none'));
            regAlgs.forEach(el => el.classList.add('d-none'));
            // Uncheck regression checkboxes, check classification ones
            regAlgs.forEach(el => {
                const chk = el.querySelector('input');
                if (chk) chk.checked = false;
            });
            classAlgs.forEach(el => {
                const chk = el.querySelector('input');
                if (chk) chk.checked = true;
            });
        } else {
            classAlgs.forEach(el => el.classList.add('d-none'));
            regAlgs.forEach(el => el.classList.remove('d-none'));
            // Uncheck classification checkboxes, check regression ones
            classAlgs.forEach(el => {
                const chk = el.querySelector('input');
                if (chk) chk.checked = false;
            });
            regAlgs.forEach(el => {
                const chk = el.querySelector('input');
                if (chk) chk.checked = true;
            });
        }
    };

    for (const radio of taskRadios) {
        radio.addEventListener('change', updateAlgVisibility);
    }
    // Run once on load
    updateAlgVisibility();

    // Target Column change: uncheck its feature checkbox
    if (targetSelect) {
        targetSelect.addEventListener('change', (e) => {
            const selectedTarget = e.target.value;
            const chks = document.querySelectorAll('.feature-chk');
            chks.forEach(chk => {
                if (chk.value === selectedTarget) {
                    chk.checked = false;
                } else if (chk.value !== 'PassengerId' && chk.value !== 'id' && chk.value !== 'CustomerID') {
                    chk.checked = true;
                }
            });
            
            // Auto detect task type for new target
            fetch(`/automl/detect-task?column=${encodeURIComponent(selectedTarget)}&dataset_id=${form.dataset_id.value}`)
            .then(res => res.json())
            .then(data => {
                if (data.success) {
                    const task = data.task_type;
                    document.getElementById('task_' + task).checked = true;
                    updateAlgVisibility();
                }
            });
        });
    }

    // Toggle all features
    if (toggleFeaturesBtn) {
        let allChecked = true;
        toggleFeaturesBtn.addEventListener('click', () => {
            const chks = document.querySelectorAll('.feature-chk');
            allChecked = !allChecked;
            chks.forEach(chk => {
                if (chk.value !== targetSelect.value) {
                    chk.checked = allChecked;
                }
            });
            toggleFeaturesBtn.innerText = allChecked ? "Deselect All" : "Select All";
        });
    }

    // Start training submission
    startBtn.addEventListener('click', () => {
        // Collect features
        const featureCheckboxes = document.querySelectorAll('.feature-chk:checked');
        const selectedFeatures = Array.from(featureCheckboxes).map(c => c.value);
        
        // Collect algorithms
        const algCheckboxes = document.querySelectorAll('input[name="algorithms"]:checked');
        const selectedAlgs = Array.from(algCheckboxes).map(c => c.value);
        
        if (selectedFeatures.length === 0) {
            alert("Please select at least one feature column for training.");
            return;
        }
        if (selectedAlgs.length === 0) {
            alert("Please select at least one algorithm for comparison.");
            return;
        }
        
        const target = targetSelect.value;
        const taskType = document.querySelector('input[name="task_type"]:checked').value;
        const strategy = form.search_strategy.value;
        const cvFolds = form.cv_folds.value;
        
        // Hide setup, show progress
        document.getElementById('automl-setup-row').classList.add('d-none');
        const progressCard = document.getElementById('automl-progress-card');
        progressCard.classList.remove('d-none');
        
        // Start simulated logs
        const consoleLogs = document.getElementById('automl-console-logs');
        const progressBar = document.getElementById('automl-progress-bar');
        
        let progress = 10;
        progressBar.style.width = progress + '%';
        
        const addLog = (text, type = 'info') => {
            const line = document.createElement('div');
            line.className = type === 'info' ? 'text-white-50' : (type === 'success' ? 'text-success' : 'text-warning');
            line.innerHTML = `[${new Date().toLocaleTimeString()}] ${text}`;
            consoleLogs.appendChild(line);
            consoleLogs.scrollTop = consoleLogs.scrollHeight;
        };
        
        addLog("Initializing AutoML pipeline components...", "info");
        addLog(`Configured task type: <strong>${taskType.toUpperCase()}</strong> on target <code class="text-info">${target}</code>`, "info");
        
        // Setup updates
        let logInterval = setInterval(() => {
            if (progress < 85) {
                progress += Math.floor(Math.random() * 8) + 3;
                progressBar.style.width = progress + '%';
                
                if (progress > 25 && progress < 40) {
                    addLog("Standardizing numeric variables and imputing missing cells...", "info");
                } else if (progress >= 40 && progress < 60) {
                    addLog(`Splitting training partitions (80/20 train-test ratio)...`, "info");
                    addLog(`Beginning comparative search across ${selectedAlgs.length} models...`, "info");
                } else if (progress >= 60 && progress < 75) {
                    const randomAlg = selectedAlgs[Math.floor(Math.random() * selectedAlgs.length)];
                    addLog(`Fitting & cross-validating <strong>${randomAlg.toUpperCase()}</strong>...`, "info");
                } else if (progress >= 75) {
                    addLog("Running hyperparameter optimization on candidate champion...", "info");
                }
            }
        }, 1200);

        // Submit AutoML Request
        fetch('/automl/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                dataset_id: form.dataset_id.value,
                target_column: target,
                task_type: taskType,
                features: selectedFeatures,
                search_strategy: strategy,
                cv_folds: cvFolds,
                algorithms: selectedAlgs
            })
        })
        .then(res => res.json())
        .then(result => {
            clearInterval(logInterval);
            if (result.success) {
                progressBar.style.width = '100%';
                addLog("AutoML training completed successfully!", "success");
                addLog(`Champion selected: <strong>${result.best_model_name}</strong>`, "success");
                
                setTimeout(() => {
                    progressCard.classList.add('d-none');
                    const resultsCard = document.getElementById('automl-results-card');
                    resultsCard.classList.remove('d-none');
                    
                    // Display details
                    document.getElementById('best-model-name-display').innerText = result.best_model_name;
                    document.getElementById('best-model-params').innerText = JSON.stringify(result.best_params);
                    
                    // Populate metrics
                    const metricsGrid = document.getElementById('best-model-metrics-grid');
                    metricsGrid.innerHTML = '';
                    
                    const bestMetrics = result.leaderboard[0].metrics;
                    for (const [mName, mVal] of Object.entries(bestMetrics)) {
                        if (['confusion_matrix', 'classes', 'residuals', 'predictions', 'actuals'].includes(mName)) continue;
                        
                        const colDiv = document.createElement('div');
                        colDiv.className = 'col-6';
                        colDiv.innerHTML = `
                            <div class="p-2 rounded bg-dark border border-secondary text-center">
                                <span class="text-muted small d-block">${mName.toUpperCase()}</span>
                                <strong class="text-white">${typeof mVal === 'number' ? mVal.toFixed(4) : mVal}</strong>
                            </div>
                        `;
                        metricsGrid.appendChild(colDiv);
                    }
                    
                    // Render comparison plot
                    renderPlotlyChart('comparison-plot-container', result.comparison_plot_json);
                    
                    // Leaderboard table
                    const body = document.getElementById('leaderboard-body');
                    const headers = document.getElementById('leaderboard-headers');
                    body.innerHTML = '';
                    
                    if (taskType === 'classification') {
                        headers.innerHTML = `
                            <th>Model</th>
                            <th>F1-Score</th>
                            <th>Accuracy</th>
                            <th>Precision</th>
                            <th>Recall</th>
                        `;
                        
                        result.leaderboard.forEach(row => {
                            const tr = document.createElement('tr');
                            tr.innerHTML = `
                                <td class="text-white fw-semibold">${row.name}</td>
                                <td>${(row.metrics.f1 * 100).toFixed(2)}%</td>
                                <td>${(row.metrics.accuracy * 100).toFixed(2)}%</td>
                                <td>${(row.metrics.precision * 100).toFixed(2)}%</td>
                                <td>${(row.metrics.recall * 100).toFixed(2)}%</td>
                            `;
                            body.appendChild(tr);
                        });
                    } else {
                        headers.innerHTML = `
                            <th>Model</th>
                            <th>R² Score</th>
                            <th>MAE</th>
                            <th>RMSE</th>
                            <th>MAPE</th>
                        `;
                        result.leaderboard.forEach(row => {
                            const tr = document.createElement('tr');
                            tr.innerHTML = `
                                <td class="text-white fw-semibold">${row.name}</td>
                                <td>${row.metrics.r2.toFixed(4)}</td>
                                <td>${row.metrics.mae.toFixed(4)}</td>
                                <td>${row.metrics.rmse.toFixed(4)}</td>
                                <td>${(row.metrics.mape * 100).toFixed(2)}%</td>
                            `;
                            body.appendChild(tr);
                        });
                    }
                    
                    // Set go-to link
                    document.getElementById('view-best-model-btn').href = `/model/${result.model_id}`;
                }, 1000);
            } else {
                alert("AutoML Training failed: " + result.error);
                window.location.reload();
            }
        })
        .catch(err => {
            clearInterval(logInterval);
            console.error(err);
            alert("Error during model training session: " + err.message);
            window.location.reload();
        });
    });
}

function initPredictControllers() {
    const singleForm = document.getElementById('single-predict-form');
    const batchForm = document.getElementById('batch-predict-form');
    
    if (singleForm) {
        singleForm.addEventListener('submit', (e) => {
            e.preventDefault();
            
            const formData = new FormData(singleForm);
            const data = {};
            formData.forEach((val, key) => {
                if (key !== 'model_id') {
                    // Try parsing as number
                    const num = Number(val);
                    data[key] = isNaN(num) || val.trim() === '' ? val : num;
                }
            });
            
            const modelId = singleForm.model_id.value;
            
            fetch(`/model/${modelId}/predict`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            })
            .then(res => res.json())
            .then(result => {
                if (result.success) {
                    const resultCard = document.getElementById('predict-result-card');
                    const valEl = document.getElementById('predict-result-val');
                    const probEl = document.getElementById('predict-result-prob');
                    
                    resultCard.classList.remove('d-none');
                    valEl.innerText = result.prediction;
                    
                    if (result.confidence !== undefined) {
                        probEl.classList.remove('d-none');
                        probEl.innerText = `Confidence Score: ${(result.confidence * 100).toFixed(2)}%`;
                    } else {
                        probEl.classList.add('d-none');
                    }
                    
                    // Scroll to result card
                    resultCard.scrollIntoView({ behavior: 'smooth' });
                } else {
                    alert("Prediction error: " + result.error);
                }
            })
            .catch(err => {
                console.error(err);
                alert("Request failed: " + err.message);
            });
        });
    }

    if (batchForm) {
        batchForm.addEventListener('submit', (e) => {
            e.preventDefault();
            
            const spin = document.getElementById('batch-spin-icon');
            const icon = document.getElementById('batch-upload-icon');
            const btn = document.getElementById('batch-predict-btn');
            
            spin.classList.remove('d-none');
            icon.classList.add('d-none');
            btn.disabled = true;
            
            const modelId = batchForm.model_id.value;
            const formData = new FormData(batchForm);
            
            fetch(`/model/${modelId}/predict/batch`, {
                method: 'POST',
                body: formData
            })
            .then(res => res.json())
            .then(result => {
                spin.classList.add('d-none');
                icon.classList.remove('d-none');
                btn.disabled = false;
                
                if (result.success) {
                    const container = document.getElementById('batch-result-container');
                    const dlLink = document.getElementById('batch-download-link');
                    
                    container.classList.remove('d-none');
                    dlLink.href = `/export/prediction_results/${result.prediction_id}`;
                } else {
                    alert("Batch prediction failed: " + result.error);
                }
            })
            .catch(err => {
                spin.classList.add('d-none');
                icon.classList.remove('d-none');
                btn.disabled = false;
                console.error(err);
                alert("Request failed: " + err.message);
            });
        });
    }
}
