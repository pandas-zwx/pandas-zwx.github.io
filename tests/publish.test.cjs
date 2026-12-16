const {test}=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),os=require('node:os'),path=require('node:path'),{spawnSync}=require('node:child_process');
function cmd(cwd,cmd,args){const r=spawnSync(cmd,args,{cwd,encoding:'utf8'});assert.equal(r.status,0,r.stderr);return r.stdout.trim();}
function setup(t){
 const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'blog-publish-'));t.after(()=>fs.rmSync(tmp,{recursive:true,force:true}));
 const remote=path.join(tmp,'remote.git'),a=path.join(tmp,'local'),b=path.join(tmp,'online');
 cmd(tmp,'git',['init','--bare',remote]);cmd(tmp,'git',['init','-b','source',a]);
 for(const d of [a]){cmd(d,'git',['config','user.name','Test']);cmd(d,'git',['config','user.email','test@example.com']);}
 fs.mkdirSync(path.join(a,'tools'));fs.mkdirSync(path.join(a,'source'));
 fs.copyFileSync(path.join(__dirname,'../tools/publish.cjs'),path.join(a,'tools/publish.cjs'));
 fs.writeFileSync(path.join(a,'package.json'),JSON.stringify({scripts:{build:'node -e "process.exit(0)"'}}));fs.writeFileSync(path.join(a,'source/shared.md'),'original\n');
 cmd(a,'git',['add','.']);cmd(a,'git',['commit','-m','initial']);cmd(a,'git',['remote','add','origin','git@github.com:pandas-zwx/pandas-zwx.github.io.git']);
 cmd(a,'git',['config',`url.${remote}.insteadOf`,'git@github.com:pandas-zwx/pandas-zwx.github.io.git']);cmd(a,'git',['push','-u','origin','source']);cmd(tmp,'git',['clone','-b','source',remote,b]);
 cmd(b,'git',['config','user.name','Test']);cmd(b,'git',['config','user.email','test@example.com']);return {a,b,remote};
}
function online(b,file,value){fs.writeFileSync(path.join(b,'source',file),value);cmd(b,'git',['add','.']);cmd(b,'git',['commit','-m','online']);cmd(b,'git',['push','origin','source']);}
test('forgotten pull: preserve online moment and local article, then push',t=>{const {a,b,remote}=setup(t);online(b,'moment.md','online\n');fs.writeFileSync(path.join(a,'source/article.md'),'local\n');const r=spawnSync(process.execPath,['tools/publish.cjs'],{cwd:a,encoding:'utf8'});assert.equal(r.status,0,r.stderr);assert.equal(fs.readFileSync(path.join(a,'source/moment.md'),'utf8'),'online\n');assert.equal(cmd(a,'git',['rev-parse','HEAD']),cmd(remote,'git',['rev-parse','source']));});
test('same-line conflict: stop without overwriting remote; preserve local commit',t=>{const {a,b,remote}=setup(t);online(b,'shared.md','online\n');const before=cmd(remote,'git',['rev-parse','source']);fs.writeFileSync(path.join(a,'source/shared.md'),'local\n');const r=spawnSync(process.execPath,['tools/publish.cjs'],{cwd:a,encoding:'utf8'});assert.equal(r.status,1);assert.equal(cmd(remote,'git',['rev-parse','source']),before);assert.ok(cmd(a,'git',['diff','--name-only','--diff-filter=U']).includes('shared.md'));assert.equal(cmd(a,'git',['show','ORIG_HEAD:source/shared.md']),'local');});
test('build failure: do not push',t=>{const {a,remote}=setup(t);const before=cmd(remote,'git',['rev-parse','source']);fs.writeFileSync(path.join(a,'package.json'),JSON.stringify({scripts:{build:'node -e "process.exit(1)"'}}));const r=spawnSync(process.execPath,['tools/publish.cjs'],{cwd:a,encoding:'utf8'});assert.equal(r.status,1);assert.equal(cmd(remote,'git',['rev-parse','source']),before);});
