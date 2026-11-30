/**
 * DP_SHW_Hacking_Tool - Global JavaScript
 * 
 * УВАГА: Специфічні функції для кожної сторінки (analyzeHackathon, generateTechSpec, pollTraining)
 * безпечно інкапсульовані у відповідних HTML-шаблонах (analyze.html, ideas.html, training.html).
 * Це запобігає помилкам Null Reference Error під час пошуку DOM-елементів на інших сторінках.
 */

/**
 * ─── CSRF: автоматичний підпис мутативних запитів (етап 7 PLAN_64) ───
 *
 * Обгортає window.fetch, тому кожен POST/PUT/DELETE/PATCH отримує
 * X-CSRF-Token БЕЗ змін у шаблонах — новий виклик у майбутньому не зможе
 * «забути» про токен (це і є гард: немає місця, де можна помилитись).
 *
 * Токен = HMAC(CSRF_SECRET, "local:<година>"), TTL 1 год; при 403 — один
 * повтор зі свіжим токеном (межа години). GET/HEAD і сам ендпоінт токена
 * не чіпаємо, щоб уникнути рекурсії.
 */
(() => {
    const MUTATING = new Set(["POST", "PUT", "DELETE", "PATCH"]);
    const TOKEN_URL = "/api/csrf-token";
    let cachedToken = null;
    let pendingToken = null;

    function getToken(force = false) {
        if (!force && cachedToken) return Promise.resolve(cachedToken);
        if (!force && pendingToken) return pendingToken;
        pendingToken = fetch(TOKEN_URL, { headers: { Accept: "application/json" } })
            .then((r) => (r.ok ? r.json() : {}))
            .then((data) => {
                cachedToken = data.csrf_token || null;
                return cachedToken;
            })
            .catch(() => null)
            .finally(() => {
                pendingToken = null;
            });
        return pendingToken;
    }

    const originalFetch = window.fetch.bind(window);

    window.fetch = async function csrfAwareFetch(input, init = {}) {
        const url = typeof input === "string" ? input : (input && input.url) || "";
        const method = (
            (init && init.method) || (input && input.method) || "GET"
        ).toUpperCase();

        if (!MUTATING.has(method) || url.startsWith(TOKEN_URL)) {
            return originalFetch(input, init);
        }

        const headers = new Headers(
            (init && init.headers) || (input && input.headers) || {}
        );
        const token = await getToken();
        if (token) headers.set("X-CSRF-Token", token);

        const options = { ...init, headers };
        const response = await originalFetch(input, options);

        // Вікно токена могло змінитись між отриманням і запитом → один повтор
        if (response.status === 403 && token) {
            const fresh = await getToken(true);
            if (fresh && fresh !== token) {
                headers.set("X-CSRF-Token", fresh);
                return originalFetch(input, { ...init, headers });
            }
        }
        return response;
    };
})();

document.addEventListener("DOMContentLoaded", () => {
    console.log("⚡ DP_SHW Global JS успішно завантажено.");
    
    // АНТИКРИХКІСТЬ: Мобільне меню
    const navToggle = document.querySelector('.nav-toggle');
    const navLinks = document.querySelector('.nav-links');
    
    if (navToggle && navLinks) {
        navToggle.addEventListener('click', () => {
            const isOpen = navLinks.classList.toggle('open');
            navToggle.setAttribute('aria-expanded', isOpen);
            navToggle.textContent = isOpen ? '✕' : '☰';
        });
    }
});

/**
 * DP_SHW Toast System - Антикрихкі сповіщення
 */
class Toast {
    static container = null;
    
    static init() {
        if (!this.container) {
            // Reuse existing toast container from base.html to avoid duplicates
            this.container = document.getElementById('toast-container')
                || document.querySelector('.toast-container');
            if (!this.container) {
                this.container = document.createElement('div');
                this.container.id = 'toast-container';
                this.container.className = 'toast-container';
                this.container.setAttribute('aria-live', 'polite');
                this.container.setAttribute('aria-atomic', 'true');
                document.body.appendChild(this.container);
            }
        }
    }
    
    static show({ type = 'info', title, message, duration = 5000 }) {
        this.init();
        
        const icons = {
            success: '✅',
            warning: '⚠️',
            error: '❌',
            info: 'ℹ️'
        };
        
        const toast = document.createElement('div');
        toast.className = `toast toast--${type}`;
        toast.innerHTML = `
            <div class="toast__icon">${icons[type]}</div>
            <div class="toast__content">
                <div class="toast__title">${title}</div>
                ${message ? `<div class="toast__message">${message}</div>` : ''}
            </div>
            <button class="toast__close" aria-label="Закрити">×</button>
            <div class="toast__progress" style="animation-duration: ${duration}ms"></div>
        `;
        
        const closeBtn = toast.querySelector('.toast__close');
        closeBtn.addEventListener('click', () => this.hide(toast));
        
        this.container.appendChild(toast);
        
        setTimeout(() => this.hide(toast), duration);
        
        return toast;
    }
    
    static hide(toast) {
        toast.style.animation = 'toastSlideIn 200ms reverse';
        setTimeout(() => toast.remove(), 200);
    }
    
    static success(title, message) { return this.show({ type: 'success', title, message }); }
    static warning(title, message) { return this.show({ type: 'warning', title, message }); }
    static error(title, message) { return this.show({ type: 'error', title, message }); }
    static info(title, message) { return this.show({ type: 'info', title, message }); }
}

window.Toast = Toast;
