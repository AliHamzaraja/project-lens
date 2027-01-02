// Run with node --test ask_context.test.cjs. No browser or model required.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const vm=require('node:vm');
const html=require('node:fs').readFileSync(__dirname+'/index.html','utf8');
const script=html.split('<script>')[1].split('</script>')[0];
new vm.Script(script);
const helpers=script.slice(script.indexOf('function citedNames'),script.indexOf('// End Ask context'));
const formatSource=script.slice(script.indexOf('function sourceName'),script.indexOf('function presentSources'));
const {citedNames,resolvePerson,candidatePeople,needsPerson}=vm.runInNewContext(formatSource+helpers+';({citedNames,resolvePerson,candidatePeople,needsPerson})');
const evidence={mode:'generated',answer:'Ava Lane became director [1].',sources:[{text:'Ava Lane became director in April.'}]};
test('fresh search uses the person, never the previous claim',()=>{
 const names=citedNames(evidence);
 assert.equal(resolvePerson('When did she join?',names)[0].query,'When did Ava Lane join?');
 assert.equal(resolvePerson('What was her role?',names)[0].query,'What was Ava Lane’s role?');
 assert.equal(resolvePerson('Who hired her?',names)[0].query,'Who hired Ava Lane?');
});
test('unsupported and wrongly cited names are ignored',()=>{
 for(const change of [{mode:'abstained'},{mode:'search'},{answer:'Ava Lane [2]'},{answer:'Max Bells [1]'},{answer:'Ava Lane'}])
   assert.equal(citedNames({...evidence,...change}).length,0);
});
test('multiple people produce separate choices',()=>{
 const data={mode:'extractive',answer:'Ava Lane [1] and Sam Jones [2]',sources:[...evidence.sources,{text:'Sam Jones was elected.'}]};
 const options=resolvePerson('When did he join?',citedNames(data));
 assert.equal(options.length,2);
 assert.equal(options[1].query,'When did Sam Jones join?');
});
test('no context, contractions and independent questions are left alone',()=>{
 assert.equal(resolvePerson('When did she join?',[]),null);
 for(const text of ['When did the project start?', 'Was she with him?', 'Where is it?', "She’s new?",'Did he replace Ray Jones?'])
   assert.equal(resolvePerson(text,['Sam Jones']),null);
});
test('Ask form submits expanded text, compares independently and forgets after reset',async()=>{
 const elements={},sent=[];
 function node(){
   return {setAttribute(){},value:'',children:[],classList:{remove(){}},append(...n){this.children.push(...n)},
     replaceChildren(){this.children=[]},insertBefore(){},focus(){},addEventListener(){},
     getBoundingClientRect(){return {top:0,bottom:0}}};
 }
 const $=s=>elements[s]??=node();
 const context={$,clearTimeout,out:node(),input:node(),pick:node(),generation:{checked:true},modelPicker:{value:'model'},
   seq:0,locked:false,doc:{},performance,document:{},window:{scrollBy(){}},notice:node(),
   busy(x){context.locked=x},block:node,showPassages(){},labelFor(){},sourcePayload:()=>({document_id:'doc'}),
   request:async(url,opts)=>{sent.push(JSON.parse(opts.body));return evidence},
   switchView(){},clearQuestions(){},questions:node(),updateCount(){}};
 const code=formatSource+script.slice(script.indexOf('function citedNames'),script.indexOf('for(let i=0;i<38;i++'))+
    script.slice(script.indexOf('function resetChat()'),script.indexOf("$('#reset').onclick"));
 vm.runInNewContext(code,context);
 async function submit(text){context.input.value=text;await $('form').onsubmit({preventDefault(){}})}
 await submit('Who became director?');
 await submit('When did she join?');
 assert.equal(sent[1].question,'When did Ava Lane join?');
 assert.equal(sent[1].document_id,'doc');
 context.out.children[1].children.at(-1).onclick();
 assert.equal(context.questions.value,sent[1].question);
 context.resetChat();
 await submit('When did she join?');
 assert.equal(sent[2].question,'When did she join?');
 assert.equal(sent[2].generate,false);
 assert.equal(elements['#contextBar'].hidden,false);
 context.doc.saved=true;
 const chat={id:9,title:'Director',updated:new Date().toISOString()};
 context.restoreChats({active:9,chats:[chat],turns:[
   {original:'Who became director?',search:'Who became director?',seconds:0.2,data:evidence}
 ]});
 context.request=async(url,opts)=>{
   assert.equal(url,'/chat');
   const payload=JSON.parse(opts.body);
   sent.push(payload);
   return {chat,turn:{original:payload.original,search:payload.question,seconds:0.3,data:evidence}};
 };
 await submit('What was her role?');
 assert.equal(sent[3].chat_id,9);
 assert.equal(sent[3].original,'What was her role?');
 assert.equal(sent[3].question,'What was Ava Lane’s role?');
 $('#newChat').onclick();
 const calls=[];
 context.request=async(url,opts)=>{
   calls.push(url);
   sent.push(JSON.parse(opts.body));
   return evidence;
 };
 await submit('What was her role?');
 assert.deepEqual(calls,['/ask']);
 assert.equal(sent[4].generate,false);
 assert.equal(sent[4].chat_id,undefined);
 assert.equal(sent[4].question,'What was her role?');
});
test('single PDF role follow-up uses cited name across PDF line breaks',()=>{
 const source={title:'Cedar_Tool_Library.pdf · Page 1',page:1,text:'Owen\nKim served as interim manager.'};
 const names=citedNames({...evidence,sources:[source],answer:'The interim manager was Owen Kim. [1]'});
 assert.equal(resolvePerson('What was his role?',names)[0].query,'What was Owen Kim’s role?');
 assert.equal(citedNames({...evidence,sources:[{text:'Ava Laney'}]}).length,0);
});
test('single PDF chips display the page once and empty results explain the search',()=>{
 const fmt=script.slice(script.indexOf('function sourceName'),script.indexOf('function presentSources'));
 const label=script.slice(script.indexOf('function labelFor'),script.indexOf('\n}',script.indexOf('function labelFor'))+2);
 const api=vm.runInNewContext(fmt+label+';({sourceName,labelFor})',{modelNames:{}});
 assert.equal(api.sourceName({title:'Sample_File.pdf · Page 12',page:12}),'Sample File');
 assert.equal(api.labelFor({mode:'abstained',sources:[]}), 'No matching passages');
});
test('possessive wording keeps only the person for the next search',()=>{
 const names=citedNames({...evidence,answer:'Ava Lane’s role was director [1].'});
 assert.equal(resolvePerson('When did she start?',names)[0].query,'When did Ava Lane start?');
});
test('new PDF chat suggests people from relevant clauses and labels their sources',()=>{
 const sources=[
  {title:'North_Site.pdf · Page 1',text:'Tim West served as interim manager. Ava Lane became permanent manager.'},
  {filename:'South_Site.pdf',text:'Sam Jones became permanent manager while Lee Drake served as chair.'}
 ];
 for(const pronoun of ['he','she','they']){
   const q='When did '+pronoun+' become permanent manager?';
   assert.ok(needsPerson(q));
   const people=candidatePeople(q,sources);
   assert.deepEqual([...people.keys()],['Ava Lane','Sam Jones']);
   assert.deepEqual([...people.get('Sam Jones')],['South Site']);
   assert.equal(resolvePerson(q,['Ava Lane and Sam Jones'])[0].query,'When did Ava Lane and Sam Jones become permanent manager?');
 }
});
test('explicit questions bypass suggestions and absent evidence produces no names',()=>{
 assert.equal(needsPerson('When did Ava Lane join?'),false);
 assert.equal(candidatePeople('What was his role?',[]).size,0);
 assert.equal(resolvePerson('What was their role?',['Sam Jones'])[0].query,'What was Sam Jones’s role?');
});

const exportCode=script.slice(script.indexOf('function chatSnapshot'),script.indexOf("$('#exportChat').onchange"));
const {chatSnapshot,chatMarkdown}=vm.runInNewContext(formatSource+exportCode+';({chatSnapshot,chatMarkdown})');
test('export preserves rewritten questions and citation order without passage text',()=>{
 const data={...evidence,chat_model:'qwen2.5:7b',answer:'April [2]',sources:[
   {title:'Other.pdf',page:3},{title:'Ava_Lane.pdf · Page 1',page:1,text:'private passage'}]};
 const chat=chatSnapshot('Staff','Other.pdf · Ava_Lane.pdf',[
   {original:'When did she join?',search:'When did Ava Lane join?',seconds:0.1,at:'2026-12-30T10:00Z',data}]);
 const md=chatMarkdown(chat);
 for(const part of ['Staff','When did she join?','When did Ava Lane join?','April [2]','[2] Ava Lane · Page 1','qwen2.5:7b','2026-12-30T10:00Z'])
   assert.ok(md.includes(part));
 assert.equal(JSON.parse(JSON.stringify(chat)).turns[0].sources[1].number,2);
 assert.ok(!JSON.stringify(chat).includes('private passage'));
});
test('Markdown keeps user text literal and supports no sources',()=>{
 const md=chatMarkdown(chatSnapshot('Example','Test.pdf',[{original:'Test',search:'Test',seconds:1,
   data:{mode:'abstained',answer:'No evidence.\n<img src="example"> '}}]));
 assert.ok(md.includes('\n    <img'));
 assert.ok(!md.includes('Searched for'));
 assert.ok(!md.includes('Retrieved sources'));
});

test('her before a time phrase stays an object, her role stays possessive',()=>{
 const query=q=>resolvePerson(q,['Maya Reed'])[0].query;
 assert.equal(query('Who hired her in June?'),'Who hired Maya Reed in June?');
 assert.equal(query('Who met her after lunch?'),'Who met Maya Reed after lunch?');
 assert.equal(query('What was her role in June?'),'What was Maya Reed’s role in June?');
});
test('cited accented names survive PDF normalization and explicit names bypass expansion',()=>{
 const data={...evidence,answer:'José Silva was director [1].',sources:[{text:'Jose\u0301 Silva was director.'}]};
 assert.deepEqual([...citedNames(data)],['José Silva']);
 assert.equal(resolvePerson('Did José Silva hire her?',['Maya Reed']),null);
 assert.equal(citedNames({...data,sources:[{text:'José Silvano'}]}).length,0);
});

test('coverage is separate from cited answers and old saved turns stay intact',()=>{
 const {displayEvidence}=vm.runInNewContext(formatSource+';({displayEvidence})');
 const old={answer:'Six tables [1]. No matching passages in Payment.png.',sources:[{}]};
 const shown=displayEvidence(old,['Order.jpg','Payment.png']);
 assert.equal(shown.answer,'Six tables [1].');
 assert.equal(shown.missing[0],'Payment.png');
 assert.equal(displayEvidence(old,['A','B']),old);
 assert.equal(displayEvidence({...old,sources:[]},['Order.jpg','Payment.png']).answer,old.answer);
 assert.equal(displayEvidence({...old,missing:['Payment.png']}).answer,shown.answer);
 assert.ok(old.answer.includes('No matching'));
});

test('coverage notes survive chat export',()=>{
 const {chatSnapshot,chatMarkdown}=vm.runInNewContext(exportCode+';({chatSnapshot,chatMarkdown})');
 const chat=chatSnapshot('Orders','Orders',[{original:'Q',search:'Q',data:{
   mode:'generated',answer:'Six tables [1].',missing:['Payment.png'],sources:[]}}]);
 assert.equal(chat.turns[0].missing[0],'Payment.png');
 assert.ok(chatMarkdown(chat).includes('Payment.png'));
});

test('lazy types update once without rebuilding the selection or changing a later document',async()=>{
  const code=script.slice(script.indexOf('async function refreshDocumentTypes'),script.indexOf('async function refreshLibrary'));
  const line={textContent:'1 page'},meta={textContent:'1 page'},item={document_id:'a'};
  const box={item,checked:false,closest:()=>({querySelector:()=>({querySelector:()=>line})})};
  let calls=0;
  const ctx={doc:{...item},choices:()=>[box],$:()=>meta,request:async()=>{
    calls++;
    return {enabled:true,documents:[{document_id:'a',document_type:'Invoice'}]};
  }};
  const refresh=vm.runInNewContext(code+';refreshDocumentTypes',ctx);
  const pending=refresh();
  ctx.doc={...item};
  await pending;
  assert.equal(line.textContent,'1 page');
  await refresh();
  await refresh();
  assert.equal(calls,2);
  assert.equal(line.textContent,'Invoice · 1 page');
  assert.equal(meta.textContent,line.textContent);
  assert.equal(box.checked,false);
});

test('a summary refresh replaces a previously saved Other label',async()=>{
  const code=script.slice(script.indexOf('async function refreshDocumentTypes'),script.indexOf('async function refreshLibrary'));
  const item={document_id:'a',document_type:'Other'};
  const meta={textContent:'Other · 2 pages'},line={...meta};
  const box={item,closest:()=>({querySelector:()=>({querySelector:()=>line})})};
  const ctx={doc:{...item},choices:()=>[box],$:()=>meta,request:async()=>({
    enabled:true,documents:[{document_id:'a',document_type:'Mixed · Order + Invoice'}]
  })};
  const refresh=vm.runInNewContext(code+';refreshDocumentTypes',ctx);
  await refresh(true);
  await refresh(true);
  assert.equal(line.textContent,'Mixed · Order + Invoice · 2 pages');
  assert.equal(meta.textContent,line.textContent);
});

test('live drafts handle fragmented UTF-8, retries and interrupted responses', async()=>{
  const parse=vm.runInNewContext(script.slice(script.indexOf('async function readDraft'),script.indexOf('async function request('))+';readDraft',{TextDecoder});
  const feed=events=>({body:new ReadableStream({start(c){
    for(const byte of Buffer.from(events.map(e=>JSON.stringify(e)+'\n').join('')))c.enqueue(Uint8Array.of(byte));
    c.close();
  }})});
  const seen=[];
  const frames=[{type:'start',attempt:1},{type:'delta',text:'José'},{type:'start',attempt:2},{type:'delta',text:'Anna'}];
  const result=await parse(feed([...frames,{type:'final',result:{answer:'Final'}}]),s=>seen.push(s));
  assert.ok(seen[1].includes('José'));
  assert.ok(seen.at(-1).includes('Anna')&&!seen.at(-1).includes('José'));
  assert.equal(result.answer,'Final');
  await assert.rejects(parse(feed(frames),()=>{}),/interrupted/);
});
