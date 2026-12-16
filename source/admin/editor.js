(async()=>{
 try {
  const settings=await (await fetch('/admin/settings.json',{cache:'no-store'})).json();
  if(!settings.auth_url){document.getElementById('status').textContent='The editor is being connected to GitHub. Authentication setup is not finished yet.';return;}
  if(!window.CMS)throw new Error('Editor failed to load. Please refresh.');
  document.getElementById('setup').remove();
  CMS.init({config:{load_config_file:false,backend:{name:'github',repo:'pandas-zwx/pandas-zwx.github.io',branch:'source',base_url:settings.auth_url,auth_endpoint:'auth'},site_url:'https://pandas-zwx.github.io',display_url:'https://pandas-zwx.github.io',logo_url:'/images/pandas-mark.svg',media_folder:'source/images/moments',public_folder:'/images/moments',publish_mode:'simple',collections:[{name:'moments',label:'Moments',label_singular:'Moment',folder:'content/moments',create:true,delete:true,extension:'yml',format:'yaml',slug:'{{year}}{{month}}{{day}}{{hour}}{{minute}}{{second}}-{{slug}}',preview_path:'moments/{{slug}}/',summary:'{{date}} · {{title}}',fields:[{label:'Short title',name:'title',widget:'string',hint:'A short name to help you find this moment in the editor.'},{label:'Date',name:'date',widget:'datetime',format:'YYYY-MM-DDTHH:mm:ssZ'},{label:'Your moment',name:'content',widget:'markdown'},{label:'Photos (optional)',name:'photos',widget:'list',required:false,default:[],hint:'Optional — leave empty to publish a text-only moment.',field:{label:'Photo',name:'photo',widget:'image',required:false,allow_multiple:false}}]}]}});
 }catch(e){document.getElementById('status').textContent=e.message;}
})();
