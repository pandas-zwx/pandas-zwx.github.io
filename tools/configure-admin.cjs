const fs=require('node:fs');
const path=require('node:path');
const value=process.argv[2];
if(!value)throw new Error('Usage: node tools/configure-admin.cjs https://pandas-moments-auth.YOUR-SUBDOMAIN.workers.dev');
const url=new URL(value);
if(url.protocol!=='https:'||!url.hostname.endsWith('.workers.dev')||url.username||url.password||url.search||url.hash||!['/',''].includes(url.pathname))throw new Error('Expected the HTTPS root URL of your Cloudflare Worker.');
fs.writeFileSync(path.join(__dirname,'../source/admin/settings.json'),JSON.stringify({auth_url:url.origin},null,2)+'\n');
console.log('Editor authentication URL saved. Run npm run publish to publish this setting.');
