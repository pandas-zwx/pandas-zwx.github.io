'use strict';
// A compact footer kept outside the installed theme so npm updates preserve it.
hexo.extend.filter.register('after_render:html', function (html) {
  const year = new Date().getFullYear();
  return html.replace(/<footer class="footer\b[\s\S]*?<\/footer>/, `<footer class="footer pandas-footer"><div>© 2025 - ${year}&nbsp;&nbsp; <a href="/">Pandas-zwx</a></div><div class="pandas-powered">POWERED BY <a href="https://hexo.io" target="_blank" rel="noopener noreferrer">Hexo</a></div></footer>`);
});
