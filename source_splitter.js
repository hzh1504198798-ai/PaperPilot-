export default function () {
    const storageKey = "paperpilot.sourceWidth";
    let width = 32;
    try {
        const saved = Number(localStorage.getItem(storageKey));
        if (Number.isFinite(saved) && saved >= 25 && saved <= 55) width = saved;
    } catch (_) { /* Storage can be disabled by the browser. */ }

    let layout;
    let primary;
    let dragging = false;
    let pointerId;
    let startX;
    let startWidth;
    const divider = document.createElement("div");
    divider.className = "source-divider";
    divider.tabIndex = 0;
    divider.setAttribute("role", "separator");
    divider.setAttribute("aria-orientation", "vertical");
    divider.setAttribute("aria-label", "\u8c03\u6574\u539f\u6587\u6838\u5bf9\u680f\u5bbd\u5ea6");
    divider.setAttribute("aria-valuemin", "25");
    divider.setAttribute("aria-valuemax", "55");
    divider.title = "\u62d6\u52a8\u8c03\u6574\u5bbd\u5ea6\uff0c\u53cc\u51fb\u6062\u590d\u9ed8\u8ba4";

    function position() {
        if (!layout || !primary) return;
        const gap = parseFloat(getComputedStyle(layout).columnGap) || 24;
        divider.style.left = `${primary.getBoundingClientRect().width + gap / 2}px`;
    }

    function apply(value) {
        width = Math.max(25, Math.min(55, value));
        layout.style.setProperty("--main-width", `${100 - width}fr`);
        layout.style.setProperty("--source-width", `${width}fr`);
        divider.setAttribute("aria-valuenow", String(Math.round(width)));
        divider.setAttribute("aria-valuetext", `${Math.round(width)}%`);
        position();
    }

    function save() {
        try { localStorage.setItem(storageKey, String(width)); } catch (_) { /* Optional persistence. */ }
    }

    function finish() {
        if (!dragging) return;
        dragging = false;
        document.body.classList.remove("source-resizing");
        if (divider.hasPointerCapture(pointerId)) divider.releasePointerCapture(pointerId);
        save();
    }

    divider.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) return;
        event.preventDefault();
        dragging = true;
        pointerId = event.pointerId;
        startX = event.clientX;
        startWidth = width;
        divider.setPointerCapture(pointerId);
        divider.focus({preventScroll: true});
        document.body.classList.add("source-resizing");
    });
    divider.addEventListener("pointermove", (event) => {
        if (!dragging || event.pointerId !== pointerId) return;
        const gap = parseFloat(getComputedStyle(layout).columnGap) || 24;
        const available = layout.getBoundingClientRect().width - gap;
        if (available > 0) apply(startWidth - (event.clientX - startX) / available * 100);
    });
    divider.addEventListener("pointerup", finish);
    divider.addEventListener("pointercancel", finish);
    divider.addEventListener("lostpointercapture", finish);
    divider.addEventListener("dblclick", () => { apply(32); save(); });
    divider.addEventListener("keydown", (event) => {
        const values = {ArrowLeft: width + 1, ArrowRight: width - 1, Home: 25, End: 55};
        if (!(event.key in values)) return;
        event.preventDefault();
        apply(values[event.key]);
        save();
    });

    const resizeObserver = new ResizeObserver(position);
    // Streamlit can replace the columns during a rerun; reattach only if needed.
    function attach() {
        const source = document.querySelector(".st-key-source_panel")?.closest('[data-testid="stColumn"]');
        const nextLayout = source?.parentElement;
        if (!nextLayout || (layout === nextLayout && divider.isConnected)) return;
        finish();
        resizeObserver.disconnect();
        if (layout && layout !== nextLayout) layout.classList.remove("resizable-workspace");
        layout = nextLayout;
        primary = layout.querySelector(':scope > [data-testid="stColumn"]');
        layout.classList.add("resizable-workspace");
        layout.appendChild(divider);
        apply(width);
        resizeObserver.observe(layout);
        resizeObserver.observe(primary);
    }
    attach();
    const observer = new MutationObserver(attach);
    observer.observe(document.querySelector('[data-testid="stMain"]') || document.body,
                     {childList: true, subtree: true});
    return () => {
        finish();
        observer.disconnect();
        resizeObserver.disconnect();
        divider.remove();
        if (layout) {
            layout.classList.remove("resizable-workspace");
            layout.style.removeProperty("--main-width");
            layout.style.removeProperty("--source-width");
        }
    };
}
