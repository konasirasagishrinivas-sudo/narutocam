function showSection(sectionId, button) {
    document.querySelectorAll('.app-section').forEach(s => s.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    
    document.getElementById(sectionId).classList.add('active');
    if (button) button.classList.add('active');
}

let narutoCamToken = null;

async function loadToken() {
    try {
        const res = await fetch('/get_token');
        const data = await res.json();
        narutoCamToken = data.token;
    } catch (error) {
        console.error('Failed to load token', error);
    }
}

function authHeaders() {
    return narutoCamToken ? { 'X-NarutoCam-Token': narutoCamToken } : {};
}


async function loadKnownSigns() {
    try {
        const res = await fetch('/get_known_signs');
        const signs = await res.json();
        const selector = document.getElementById('signSelector');
        selector.innerHTML = '';
        if (!signs || signs.length === 0) {
            const opt = document.createElement('option');
            opt.value = '';
            opt.disabled = true;
            opt.selected = true;
            opt.textContent = 'No signs trained yet';
            selector.appendChild(opt);
            return;
        }
        for (const sign of signs) {
            const opt = document.createElement('option');
            opt.value = sign;
            opt.textContent = sign;
            selector.appendChild(opt);
        }
    } catch (error) {
        console.error('Failed to load known signs', error);
    }
}


async function loadJutsuLibrary() {
    try {
        const [recipesRes, settingsRes] = await Promise.all([
            fetch('/get_jutsus'),
            fetch('/get_jutsu_settings')
        ]);
        const recipes = await recipesRes.json();
        const enabled = await settingsRes.json();
        const grid = document.getElementById('jutsuGrid');
        grid.innerHTML = '';

        for (const [name, recipe] of Object.entries(recipes)) {
            const card = document.createElement('div');
            card.className = 'glass-card jutsu-card';
            card.innerHTML = `
                <div class="jutsu-card-header">
                    <div>
                        <h3>${name}</h3>
                        <p>${recipe.join(' → ')}</p>
                    </div>
                    <label class="toggle-switch">
                        <input type="checkbox" data-jutsu="${name}" ${enabled[name] ? 'checked' : ''}>
                        <span class="slider"></span>
                    </label>
                </div>
            `;
            grid.appendChild(card);
        }

        document.querySelectorAll('input[data-jutsu]').forEach(input => {
            input.addEventListener('change', async (event) => {
                const name = event.target.dataset.jutsu;
                const enabledState = event.target.checked;
                try {
                    await fetch('/set_jutsu_enabled', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json', ...authHeaders() },
                        body: JSON.stringify({ name, enabled: enabledState })
                    });
                } catch (error) {
                    console.error('Failed to update jutsu toggle', error);
                }
            });
        });
    } catch (error) {
        console.error('Failed to load jutsu library', error);
    }
}

async function updateScanStatus() {
    try {
        const res = await fetch('/scan_status');
        const data = await res.json();
        const status = document.getElementById('statusUpdate');
        const comboText = data.combo && data.combo.length ? data.combo.join(' → ') : 'No combo yet';
        status.textContent = `${data.save_status} | ${data.sign} | Combo: ${comboText}`;
    } catch (error) {
        console.error('Scan status failed', error);
    }
}

async function saveSign() {
    const selector = document.getElementById('signSelector');
    const signName = selector.value;
    try {
        const res = await fetch('/save_sign', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', ...authHeaders() },
            body: JSON.stringify({ name: signName })
        });
        const data = await res.json();
        const status = document.getElementById('statusUpdate');
        status.textContent = data.message || data.error;
    } catch (error) {
        document.getElementById('statusUpdate').textContent = 'Unable to send save request.';
        console.error(error);
    }
}

// Set the video feed source
const arenaFeed = document.getElementById('videoFeed');
const dojoFeed = document.getElementById('dojoVideoFeed');
if (arenaFeed) arenaFeed.src = "/video_feed";
if (dojoFeed) dojoFeed.src = "/video_feed";

document.getElementById('sealBtn').addEventListener('click', saveSign);
setInterval(updateScanStatus, 1000);
updateScanStatus();
loadJutsuLibrary();

// Virtual Camera Toggle
async function loadVcamStatus() {
    try {
        const res = await fetch('/get_vcam_status');
        const data = await res.json();
        const toggle = document.getElementById('vcamToggle');
        const status = document.getElementById('vcamStatus');
        toggle.checked = data.enabled;
        status.textContent = data.enabled ? 'ON' : 'OFF';
    } catch (error) {
        console.error('Failed to load vcam status', error);
    }
}

async function toggleVcam() {
    const toggle = document.getElementById('vcamToggle');
    const status = document.getElementById('vcamStatus');
    try {
        const res = await fetch('/set_vcam_enabled', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', ...authHeaders() },
            body: JSON.stringify({ enabled: toggle.checked })
        });
        const data = await res.json();
        status.textContent = data.enabled ? 'ON' : 'OFF';
    } catch (error) {
        console.error('Failed to toggle vcam', error);
    }
}

document.getElementById('vcamToggle').addEventListener('change', toggleVcam);
loadVcamStatus();
loadKnownSigns();
loadToken();