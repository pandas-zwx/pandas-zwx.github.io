// GitHub OAuth bridge for this blog's Decap editor. No secrets belong in this file.
const headers={'Cache-Control':'no-store','Referrer-Policy':'no-referrer','X-Content-Type-Options':'nosniff'};
const cookieName='__Host-decap_state';
const cookie=(value,maxAge)=>`${cookieName}=${value}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=${maxAge}`;
const text=(message,status=400)=>new Response(message,{status,headers});
export default {
 async fetch(request,env) {
  const url=new URL(request.url);
  if(request.method!=='GET') return text('Method not allowed',405);
  if(url.pathname==='/') return text('Pandas Moments authentication service',200);
  if(!env.GITHUB_CLIENT_ID || !env.GITHUB_CLIENT_SECRET) return text('Authentication setup is incomplete.',503);
  const origin='https://pandas-zwx.github.io';
  if(url.pathname==='/auth') {
   const state=crypto.randomUUID();
   const target=new URL('https://github.com/login/oauth/authorize');
   target.search=new URLSearchParams({client_id:env.GITHUB_CLIENT_ID,redirect_uri:url.origin+'/callback',scope:'public_repo',state}).toString();
   return new Response(null,{status:302,headers:{...headers,Location:target.href,'Set-Cookie':cookie(state,600)}});
  }
  if(url.pathname!=='/callback') return text('Not found',404);
  const state=url.searchParams.get('state');
  const saved=(request.headers.get('Cookie')||'').split(';').map(s=>s.trim()).find(s=>s.startsWith(cookieName+'='))?.slice(cookieName.length+1);
  if(!state||!saved||state!==saved||!url.searchParams.get('code')) return text('Login expired or invalid. Close this window and try again.');
  try {
   const response=await fetch('https://github.com/login/oauth/access_token',{method:'POST',headers:{Accept:'application/json','Content-Type':'application/json'},body:JSON.stringify({client_id:env.GITHUB_CLIENT_ID,client_secret:env.GITHUB_CLIENT_SECRET,code:url.searchParams.get('code'),redirect_uri:url.origin+'/callback'})});
   const result=await response.json();
   if(!response.ok||!result.access_token) return text('GitHub authorization failed.');
   const apiHeaders={Authorization:`Bearer ${result.access_token}`,Accept:'application/vnd.github+json','User-Agent':'pandas-moments-editor','X-GitHub-Api-Version':'2022-11-28'};
   const user=await fetch('https://api.github.com/user',{headers:apiHeaders});
   if(!user.ok||(await user.json()).login?.toLowerCase()!=='pandas-zwx') return text('Only the blog owner can use this editor.',403);
   const repo=await fetch('https://api.github.com/repos/pandas-zwx/pandas-zwx.github.io',{headers:apiHeaders});
   if(!repo.ok||!(await repo.json()).permissions?.push) return text('Repository write access is required.',403);
   const message='authorization:github:success:'+JSON.stringify({token:result.access_token,provider:'github'});
   const nonce=crypto.randomUUID();
   const safe=JSON.stringify(message).replaceAll('<','\\u003c');
   const html=`<!doctype html><meta charset="utf-8"><title>Login complete</title><p>Completing login. You may close this window after the editor opens.</p><script nonce="${nonce}">const target=${JSON.stringify(origin)};const receive=(event)=>{if(event.origin!==target||event.source!==window.opener||event.data!=='authorizing:github')return;window.removeEventListener('message',receive);window.opener.postMessage(${safe},target);window.close();};window.addEventListener('message',receive);if(window.opener)window.opener.postMessage('authorizing:github',target);</script>`;
   return new Response(html,{headers:{...headers,'Content-Type':'text/html; charset=utf-8','Set-Cookie':cookie('',0),'Content-Security-Policy':`default-src 'none'; script-src 'nonce-${nonce}'; base-uri 'none'; frame-ancestors 'none'`}});
  } catch {return text('Unable to contact GitHub. Please try again later.',502);}
 }
};
