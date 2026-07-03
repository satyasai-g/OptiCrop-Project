// main.js - Client side logic for OptiCrop

document.addEventListener('DOMContentLoaded', function() {
    const predictForm = document.getElementById('predictForm');
    const loadingOverlay = document.getElementById('loadingOverlay');
    const resetButton = document.getElementById('resetBtn');

    // Show loading spinner on form submit if validation passes
    if (predictForm) {
        predictForm.addEventListener('submit', function(e) {
            // Basic custom validation
            let isValid = true;
            const fields = [
                { id: 'N', label: 'Nitrogen', min: 0, max: 150 },
                { id: 'P', label: 'Phosphorus', min: 5, max: 150 },
                { id: 'K', label: 'Potassium', min: 5, max: 250 },
                { id: 'temperature', label: 'Temperature', min: 0, max: 50 },
                { id: 'humidity', label: 'Humidity', min: 0, max: 100 },
                { id: 'ph', label: 'pH', min: 0, max: 14 },
                { id: 'rainfall', label: 'Rainfall', min: 0, max: 400 }
            ];

            for (const field of fields) {
                const element = document.getElementById(field.id);
                if (!element) continue;
                
                const val = parseFloat(element.value);
                
                if (isNaN(val)) {
                    alert(`Please enter a valid number for ${field.label}.`);
                    element.focus();
                    isValid = false;
                    break;
                }
                
                if (val < field.min || val > field.max) {
                    alert(`${field.label} must be between ${field.min} and ${field.max}.`);
                    element.focus();
                    isValid = false;
                    break;
                }
            }

            if (!isValid) {
                e.preventDefault(); // Stop submission
            } else {
                // Show loading spinner
                if (loadingOverlay) {
                    loadingOverlay.style.display = 'flex';
                }
            }
        });
    }

    // Reset button functionality
    if (resetButton && predictForm) {
        resetButton.addEventListener('click', function() {
            predictForm.reset();
        });
    }
});
