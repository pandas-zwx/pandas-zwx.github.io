'use strict';
const fs = require('fs');
const path = require('path');
const yaml = require('js-yaml');
const escape = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function moments() {
  const dir = path.join(hexo.base_dir, 'content/moments');
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir).filter(f => f.endsWith('.yml')).map(file => {
    const id = file.slice(0, -4);
    if (!/^[\p{L}\p{M}\p{N}_-]+$/u.test(id)) throw new Error(`Invalid moment filename: ${file}`);
    const entry = yaml.load(fs.readFileSync(path.join(dir, file), 'utf8'));
    if (!entry || typeof entry.content !== 'string' || !entry.date || !Number.isFinite(Date.parse(entry.date))) throw new Error(`Invalid moment: ${file}`);
    const rawPhotos = entry.photos || [];
    if (!Array.isArray(rawPhotos)) throw new Error(`Invalid photos in ${file}`);
    const photos = rawPhotos.filter(p => p !== null && p !== '');
    if (!Array.isArray(photos) || photos.some(p => typeof p !== 'string' || !p.startsWith('/images/moments/'))) throw new Error(`Invalid photo path in ${file}`);
    return {...entry, id, photos, url: `/moments/${id}/`};
  }).sort((a,b) => Date.parse(b.date) - Date.parse(a.date));
}
function card(entry, detail = false) {
  const photos = entry.photos.map(src => `<a href="${escape(src)}"><img src="${escape(src)}" alt="Moment photo" loading="lazy"></a>`).join('');
  const date = new Date(entry.date).toLocaleString('en-GB', {timeZone:'Asia/Shanghai',year:'numeric',month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'});
  const body = hexo.render.renderSync({text:entry.content,engine:'markdown'});
  const title = !detail && entry.title ? `<h2 class="moment-title"><a href="${escape(entry.url)}">${escape(entry.title)}</a></h2>` : '';
  const avatar = hexo.theme.config.defaults.avatar;
  return `<article class="moment-card"><header><img src="${escape(avatar)}" alt="Pandas-zwx avatar"><div><strong>Pandas-zwx</strong><time datetime="${escape(entry.date)}">${escape(date)}</time></div></header>${title}${body}${photos ? `<div class="moment-photos">${photos}</div>` : ''}${detail ? '' : `<p><a href="${entry.url}">Comments &amp; details →</a></p>`}</article>`;
}
hexo.extend.generator.register('moments', function () {
  return moments().map(entry => ({path:entry.url.slice(1)+'index.html',layout:'page',data:{title:entry.title || 'Moment',comment:true,comments:true,content:`<p><a href="/moments/">← All moments</a></p>${card(entry,true)}`}}));
});
hexo.extend.filter.register('after_render:html', function (html) {
  if (!html.includes('<div id="moments-feed"></div>')) return html;
  const entries = moments();
  const cards = entries.map(entry => card(entry)).join('');
  return html.replace('<div id="moments-feed"></div>', `<div id="moments-feed">${cards || '<div class="moments-empty"><span aria-hidden="true">☀</span><p>A little space for life.</p><small>Stories and snapshots will appear here.</small></div>'}</div>`);
});
