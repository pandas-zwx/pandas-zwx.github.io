// Bound the theme's optional version check, including DNS/connect delays.
const https = require('node:https');
const originalGet = https.get;
https.get = function (...args) {
  const request = Reflect.apply(originalGet, this, args);
  const target = args[0];
  if (typeof target === 'string' && target.startsWith('https://redefine-version.ohevan.com/')) {
    const timer = setTimeout(() => request.destroy(new Error('Optional theme version check timed out')), 5000);
    timer.unref();
    request.once('close', () => clearTimeout(timer));
  }
  return request;
};
