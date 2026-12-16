'use strict';
const {spawnSync}=require('node:child_process');
const fs=require('node:fs');
const path=require('node:path');
const root=path.resolve(__dirname,'..');
const cli=path.join(root,'node_modules/hexo/bin/hexo');
for (const command of ['clean','generate']) {
 const r=spawnSync(process.execPath,['--require',path.join(__dirname,'build-network-timeout.cjs'),cli,command],{cwd:root,encoding:'utf8'});
 process.stdout.write(r.stdout||'');process.stderr.write(r.stderr||'');
 if(r.status!==0 || /(?:^|\n)(?:\u001b\[[0-9;]*m)*ERROR\b/.test((r.stdout||'')+(r.stderr||''))) process.exit(r.status||1);
}
for(const file of ['index.html','moments/index.html','about/index.html','css/style.css']) {
 if(!fs.existsSync(path.join(root,'public',file))) throw new Error(`Build missing ${file}`);
}
