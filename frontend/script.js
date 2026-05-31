/**
 * AutoValuate — Car Price Prediction Frontend
 * Handles form submission, API calls, and dynamic UI updates
 */

const API_BASE = window.location.origin;

// ─── DOM Elements ──────────────────────────────────────────
const form = document.getElementById('prediction-form');
const submitBtn = document.getElementById('submit-btn');
const brandSelect = document.getElementById('brand');
const resultEmpty = document.getElementById('result-empty');
const resultContent = document.getElementById('result-content');
const priceValue = document.getElementById('price-value');
const priceInr = document.getElementById('price-inr');
const modelUsed = document.getElementById('model-used');
const confidenceBar = document.getElementById('confidence-bar');
const confidenceValue = document.getElementById('confidence-value');
const heroAccuracy = document.getElementById('hero-accuracy');

// ─── Initialize ────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    loadModelInfo();
    setupFormListeners();
    setupScrollEffects();
    setupIntersectionObserver();
});

// ─── Load Model Info from API ──────────────────────────────
async function loadModelInfo() {
    try {
        const response = await fetch(`${API_BASE}/api/info`);
        const data = await response.json();

        // Populate brand dropdown
        if (data.brands && data.brands.length > 0) {
            brandSelect.innerHTML = '<option value="">Select Brand</option>';
            data.brands.sort().forEach(brand => {
                const option = document.createElement('option');
                option.value = brand;
                option.textContent = brand;
                brandSelect.appendChild(option);
            });
            // Set default
            brandSelect.value = 'Hyundai';
        }

        // Update insight cards
        const r2Pct = (data.r2_score * 100).toFixed(1);
        document.getElementById('insight-r2').textContent = `${r2Pct}%`;
        document.getElementById('insight-mae').textContent = `₹${data.mae.toFixed(2)}L`;
        document.getElementById('insight-rmse').textContent = `₹${data.rmse.toFixed(2)}L`;
        document.getElementById('insight-model').textContent = data.model_name || '--';

        // Update hero accuracy
        heroAccuracy.textContent = `${r2Pct}%`;

    } catch (err) {
        console.error('Failed to load model info:', err);
        heroAccuracy.textContent = '95%+';
    }
}

// ─── Form Submission ───────────────────────────────────────
function setupFormListeners() {
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        await predictPrice();
    });

    // Add subtle animation on input focus
    const inputs = document.querySelectorAll('.form-input');
    inputs.forEach(input => {
        input.addEventListener('focus', () => {
            input.parentElement.style.transform = 'translateY(-1px)';
        });
        input.addEventListener('blur', () => {
            input.parentElement.style.transform = '';
        });
    });
}

async function predictPrice() {
    // Set loading state
    submitBtn.classList.add('loading');
    submitBtn.disabled = true;

    const payload = {
        brand: document.getElementById('brand').value,
        fuel_type: document.getElementById('fuel_type').value,
        transmission: document.getElementById('transmission').value,
        owner: document.getElementById('owner').value,
        seller_type: document.getElementById('seller_type').value,
        vehicle_age: parseInt(document.getElementById('vehicle_age').value),
        present_price: parseFloat(document.getElementById('present_price').value),
        kms_driven: parseInt(document.getElementById('kms_driven').value),
        engine_cc: parseInt(document.getElementById('engine_cc').value),
        power_bhp: parseFloat(document.getElementById('power_bhp').value),
        seats: parseInt(document.getElementById('seats').value),
    };

    // Validate brand selection
    if (!payload.brand) {
        showError('Please select a car brand');
        submitBtn.classList.remove('loading');
        submitBtn.disabled = false;
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });

        const data = await response.json();

        if (data.success) {
            showResult(data);
        } else {
            showError(data.error || 'Prediction failed. Please try again.');
        }
    } catch (err) {
        console.error('Prediction error:', err);
        showError('Could not connect to the prediction server. Make sure the Flask backend is running.');
    } finally {
        submitBtn.classList.remove('loading');
        submitBtn.disabled = false;
    }
}

// ─── Show Result ───────────────────────────────────────────
function showResult(data) {
    resultEmpty.style.display = 'none';
    resultContent.style.display = 'block';

    // Animate price counter
    animateCounter(priceValue, data.predicted_price, 2);
    
    priceInr.textContent = `≈ ₹${data.predicted_price_inr}`;
    modelUsed.textContent = data.model_used;
    
    // Animate confidence bar
    const confidence = data.confidence || 0;
    confidenceValue.textContent = `${confidence}%`;
    setTimeout(() => {
        confidenceBar.style.width = `${confidence}%`;
    }, 100);

    // Trigger animation
    resultContent.style.animation = 'none';
    resultContent.offsetHeight; // Force reflow
    resultContent.style.animation = 'resultReveal 0.6s ease-out';

    // Scroll result into view on mobile
    if (window.innerWidth < 1024) {
        document.getElementById('result-card').scrollIntoView({ 
            behavior: 'smooth', 
            block: 'center' 
        });
    }
}

function showError(message) {
    resultEmpty.style.display = 'none';
    resultContent.style.display = 'block';

    priceValue.textContent = '!';
    priceInr.textContent = message;
    modelUsed.textContent = '--';
    confidenceValue.textContent = '--';
    confidenceBar.style.width = '0%';
}

// ─── Counter Animation ─────────────────────────────────────
function animateCounter(element, target, decimals = 2) {
    const duration = 1200;
    const startTime = performance.now();
    const startValue = 0;

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        
        // Ease-out cubic
        const eased = 1 - Math.pow(1 - progress, 3);
        const currentValue = startValue + (target - startValue) * eased;
        
        element.textContent = currentValue.toFixed(decimals);
        
        if (progress < 1) {
            requestAnimationFrame(update);
        }
    }

    requestAnimationFrame(update);
}

// ─── Scroll Effects ────────────────────────────────────────
function setupScrollEffects() {
    const navbar = document.getElementById('navbar');
    
    window.addEventListener('scroll', () => {
        if (window.scrollY > 50) {
            navbar.style.padding = '10px 0';
            navbar.style.background = 'rgba(10, 14, 26, 0.92)';
        } else {
            navbar.style.padding = '16px 0';
            navbar.style.background = 'rgba(10, 14, 26, 0.75)';
        }
    });

    // Smooth scroll for nav links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({ behavior: 'smooth' });
            }
        });
    });
}

// ─── Intersection Observer for Animations ──────────────────
function setupIntersectionObserver() {
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.style.opacity = '1';
                entry.target.style.transform = 'translateY(0)';
            }
        });
    }, {
        threshold: 0.1,
        rootMargin: '0px 0px -50px 0px'
    });

    // Observe sections
    const sections = document.querySelectorAll('.insight-card, .about-step, .feature-card');
    sections.forEach(section => {
        section.style.opacity = '0';
        section.style.transform = 'translateY(30px)';
        section.style.transition = 'opacity 0.6s ease-out, transform 0.6s ease-out';
        observer.observe(section);
    });
}
