/* Native scrolling remains available when JavaScript is disabled. */
(() => {
  // These explicit image links open originals. Do not also trigger the theme's
  // document-level lightbox, which would remain open behind the new tab.
  const prepareFigureLinks = () => {
    document.querySelectorAll('.vae-illustration > a').forEach(link => {
      link.addEventListener('click', event => event.stopPropagation());
    });
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', prepareFigureLinks, {once: true});
  else prepareFigureLinks();
  if (customElements.get('handwritten-gallery')) return;
  class HandwrittenGallery extends HTMLElement {
    connectedCallback() {
      if (this.abort) return;
      const track = this.querySelector('.derivation-gallery__track');
      const pages = [...this.querySelectorAll('.derivation-gallery__page')];
      const links = [...this.querySelectorAll('.derivation-gallery__nav a')];
      const prev = this.querySelector('[data-gallery-prev]');
      const next = this.querySelector('[data-gallery-next]');
      const counter = this.querySelector('.derivation-gallery__counter');
      if (!track || !pages.length || !prev || !next || !counter) return;
      this.abort = new AbortController();
      const options = {signal: this.abort.signal};
      this.addEventListener('click', event => {
        if (event.target.closest('.derivation-gallery__page a')) event.stopPropagation();
      }, options);
      let current = 0;
      let frame = 0;
      const sync = () => {
        const left = track.getBoundingClientRect().left;
        current = pages.reduce((best, page, i) =>
          Math.abs(page.getBoundingClientRect().left - left) <
          Math.abs(pages[best].getBoundingClientRect().left - left) ? i : best, 0);
        counter.textContent = `${current + 1} / ${pages.length}`;
        prev.disabled = current === 0;
        next.disabled = current === pages.length - 1;
        links.forEach((link, i) => {
          if (i === current) link.setAttribute('aria-current', 'true');
          else link.removeAttribute('aria-current');
        });
      };
      const go = index => {
        const page = pages[Math.max(0, Math.min(pages.length - 1, index))];
        track.scrollTo({
          left: track.scrollLeft + page.getBoundingClientRect().left - track.getBoundingClientRect().left,
          behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'
        });
      };
      prev.hidden = next.hidden = false;
      prev.addEventListener('click', () => go(current - 1), options);
      next.addEventListener('click', () => go(current + 1), options);
      links.forEach((link, i) => link.addEventListener('click', event => {
        event.preventDefault();
        go(i);
      }, options));
      track.addEventListener('keydown', event => {
        if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
        event.preventDefault();
        go(event.key === 'Home' ? 0 : event.key === 'End' ? pages.length - 1 : current + (event.key === 'ArrowRight' ? 1 : -1));
      }, options);
      track.addEventListener('scroll', () => {
        cancelAnimationFrame(frame);
        frame = requestAnimationFrame(sync);
      }, {...options, passive: true});
      this.resizeObserver = new ResizeObserver(sync);
      this.resizeObserver.observe(track);
      this.abort.signal.addEventListener('abort', () => cancelAnimationFrame(frame), {once: true});
      sync();
    }
    disconnectedCallback() {
      this.abort?.abort();
      this.resizeObserver?.disconnect();
      this.abort = null;
    }
  }
  customElements.define('handwritten-gallery', HandwrittenGallery);
})();
