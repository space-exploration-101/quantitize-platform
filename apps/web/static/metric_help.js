(() => {
  'use strict';
  const buttons = document.querySelectorAll('button[data-metric-help]');
  if (!buttons.length) return;
  // Expand the trigger from the icon to the full label and numeric cells.
  document.querySelectorAll('table').forEach(table => {
    const rows = Array.from(table.rows);
    const headers = rows.length ? Array.from(rows[0].cells).map(cell => cell.querySelector('button[data-metric-help]')) : [];
    rows.forEach((row, rowIndex) => {
      const rowButton = rowIndex ? row.cells[0]?.querySelector('button[data-metric-help]') : null;
      Array.from(row.cells).forEach((cell, index) => {
        const source = cell.querySelector('button[data-metric-help]') || rowButton || headers[index];
        if (!source) return;
        cell.dataset.metricHelp = source.dataset.metricHelp;
        cell.dataset.metricKey = source.dataset.metricKey;
        cell.title = source.dataset.metricHelp;
        cell.classList.add('metric-help-cell');
        if (!cell.querySelector('button')) cell.tabIndex = 0;
      });
    });
  });
  const tooltip = document.createElement('div');
  tooltip.id = 'metric-help-tooltip';
  tooltip.className = 'metric-help-tooltip';
  tooltip.setAttribute('role', 'tooltip');
  // Essential styling survives an older cached stylesheet.
  Object.assign(tooltip.style, {
    position: 'fixed', zIndex: '10000', width: '380px',
    maxWidth: 'calc(100vw - 24px)', maxHeight: 'calc(100vh - 24px)',
    overflowY: 'auto', boxSizing: 'border-box', padding: '12px 16px',
    background: '#172738', color: '#fff', borderRadius: '8px',
    whiteSpace: 'pre-line', font: '14px/1.7 system-ui, sans-serif',
    textAlign: 'left', boxShadow: '0 5px 18px #0004'
  });
  tooltip.hidden = true;
  document.body.appendChild(tooltip);
  let active = null;
  let timer;
  function hide() {
    clearTimeout(timer);
    if (active) active.removeAttribute('aria-describedby');
    active = null;
    tooltip.hidden = true;
  }
  function trigger(target) {
    return target && typeof target.closest === 'function' ? target.closest('[data-metric-help]') : null;
  }
  function show(target) {
    clearTimeout(timer);
    if (active && active !== target) active.removeAttribute('aria-describedby');
    active = target;
    tooltip.textContent = target.dataset.metricHelp;
    target.setAttribute('aria-describedby', tooltip.id);
    tooltip.hidden = false;
    const rect = target.getBoundingClientRect();
    const left = Math.max(12, Math.min(rect.left, window.innerWidth - tooltip.offsetWidth - 12));
    let top = rect.bottom + 8;
    if (top + tooltip.offsetHeight > window.innerHeight - 12) top = Math.max(12, rect.top - tooltip.offsetHeight - 8);
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  }
  document.addEventListener('mouseover', event => { const target = trigger(event.target); if (target) show(target); });
  document.addEventListener('mouseout', event => {
    const next = event.relatedTarget;
    if (next && (tooltip.contains(next) || trigger(next))) return;
    timer = setTimeout(hide, 180);
  });
  document.addEventListener('focusin', event => { const target = trigger(event.target); if (target) show(target); });
  document.addEventListener('focusout', event => { if (!trigger(event.relatedTarget)) hide(); });
  document.addEventListener('click', event => {
    const target = trigger(event.target);
    if (target) show(target);
    else if (!tooltip.contains(event.target)) hide();
  });
  tooltip.addEventListener('mouseenter', () => clearTimeout(timer));
  tooltip.addEventListener('mouseleave', hide);
  document.addEventListener('keydown', event => { if (event.key === 'Escape') hide(); });
  window.addEventListener('resize', hide);
  window.addEventListener('scroll', event => { if (event.target !== tooltip) hide(); }, true);
  // Keep native titles rather than stripping the fallback.
})();
