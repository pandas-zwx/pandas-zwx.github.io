'use strict';

const pagination = require('hexo-pagination');

// Register after plugins load so this replaces the default sticky-first index.
hexo.extend.filter.register('after_init', function () {
  hexo.extend.generator.register('index', function (locals) {
    const config = this.config;
    const options = config.index_generator;
    const legacy = new Map((options.legacy_order || []).map((source, i) => [source, i]));
    // Hexo's sort returns a new Query with its own array. Keep the Query API
    // for pagination and MathJax without changing archive/tag ordering.
    const posts = locals.posts.sort('-date');
    posts.data.sort((a, b) => {
      const aOld = legacy.has(a.source);
      const bOld = legacy.has(b.source);
      if (aOld && bOld) return legacy.get(a.source) - legacy.get(b.source);
      if (aOld !== bOld) return aOld ? 1 : -1;
      return 0; // Stable sort retains newest-first order for all new articles.
    });
    return pagination(options.path || '', posts, {
      perPage: options.per_page,
      layout: ['index', 'archive'],
      format: (config.pagination_dir || 'page') + '/%d/',
      data: {__index: true}
    });
  });
});
