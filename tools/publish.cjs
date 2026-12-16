'use strict';
const {spawnSync}=require('node:child_process');
const fs=require('node:fs');
const path=require('node:path');
const root=path.resolve(__dirname,'..');
const repo='git@github.com:pandas-zwx/pandas-zwx.github.io.git';
function run(cmd,args,quiet=false) {
 const r=spawnSync(cmd,args,{cwd:root,encoding:'utf8',stdio:quiet?'pipe':'inherit'});
 if(r.status!==0) throw new Error(`${cmd} ${args.join(' ')} failed. Your changes are kept locally; nothing is force-pushed.`);
 return quiet?r.stdout.trim():'';
}
try {
 if(run('git',['branch','--show-current'],true)!=='source') throw new Error('Publish only from the source branch.');
 if(run('git',['config','--get','remote.origin.url'],true)!==repo) throw new Error('Unexpected origin; publication stopped.');
 if(run('git',['diff','--name-only','--diff-filter=U'],true)) throw new Error('Resolve existing Git conflicts first.');
 for(const state of ['rebase-merge','rebase-apply','MERGE_HEAD','CHERRY_PICK_HEAD']) {
  if(fs.existsSync(path.resolve(root,run('git',['rev-parse','--git-path',state],true)))) throw new Error('Finish or abort the existing Git operation first.');
 }
 const lock=path.resolve(root,run('git',['rev-parse','--git-path','blog-publish.lock'],true));
 let fd;try {fd=fs.openSync(lock,'wx');} catch {throw new Error('Another publish is running (or a stale blog-publish.lock exists).');}
 try {
  const staged=run('git',['diff','--cached','--name-only'],true);
  if(staged) throw new Error('Files are already staged. Commit or unstage them before automatic publication.');
  const allowed=['source','content','scaffolds','scripts','tools','tests','integrations','.github','_config.yml','_config.redefine.yml','package.json','package-lock.json','BLOG-GUIDE.md','.gitignore'];
  run('git',['add','-A','--',...allowed.filter(p=>fs.existsSync(path.join(root,p)))]);
  if(run('git',['diff','--cached','--name-only'],true)) run('git',['commit','-m',process.argv.slice(2).join(' ')||'Update blog content']);
  if(run('git',['status','--porcelain','--untracked-files=no'],true)) throw new Error('Other tracked changes remain. Save them before synchronization.');
  run('git',['fetch','origin','source']);
  try {run('git',['rebase','origin/source']);} catch(e) {throw new Error('Synchronization stopped. Resolve conflicts, then git add the resolved files and git rebase --continue; or git rebase --abort. Do not force push.');}
  run('npm',['run','build']);
  // A concurrent online edit makes this normal push fail safely. Run publish again.
  run('git',['push','origin','HEAD:source']);
  console.log('Source pushed. Check deployment: https://github.com/pandas-zwx/pandas-zwx.github.io/actions');
 } finally {if(fd!==undefined){fs.closeSync(fd);fs.unlinkSync(lock);}}
} catch(e) {console.error('\nPublication stopped: '+e.message);process.exitCode=1;}
