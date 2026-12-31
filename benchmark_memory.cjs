// Offline Ask routing benchmark. No server, model, or access to user chats.
const fs = require('node:fs');
const vm = require('node:vm');
const script = fs.readFileSync(__dirname+'/index.html','utf8').split('<script>')[1].split('</script>')[0];
function section(start,end){
  const i=script.indexOf(start), j=script.indexOf(end,i);
  if(i<0||j<i) throw Error('Update benchmark boundary for '+start);
  return script.slice(i,j);
}
const code=new vm.Script(section('function sourceName','function presentSources')+
  section('function citedNames','for(let i=0;i<38;i++')+
  section('function resetChat()', "$('#reset').onclick"));

const cedar={title:'Cedar_Tool_Library.pdf',page:1,text:'Owen Kim served as interim manager. Rosa Diaz became permanent manager on June 1.'};
const alder={title:'Alder_Studio.pdf',page:1,text:'Arun Shah became permanent manager on May 18.'};
const answer=(answer,sources=[cedar],mode='generated')=>({answer,sources,mode});
const rosa=answer('Rosa Diaz became permanent manager on June 1 [1].');
const owen=answer('Owen Kim served as interim manager [1].');
const arun=answer('Arun Shah was appointed [1].',[alder]);
const pair=answer('Arun Shah [1] and Rosa Diaz [2].',[alder,cedar]);
const query='When did they become permanent manager?';
const options=['Arun Shah','Rosa Diaz','Both people'];
const role='What was his role?';
const cases=[];
function add(group,history,question,expected,settings={}){
  cases.push({group,history,question,expected,...settings});
}
const ask=(...choices)=>({route:'clarify',choices});
const lookup=(...choices)=>({route:'lookup',choices});
const send=question=>({route:'submit',question});
for(const [data,q,result] of [
  [rosa,'When did she start?','When did Rosa Diaz start?'],
  [rosa,'What was her role?','What was Rosa Diaz’s role?'],
  [owen,role,'What was Owen Kim’s role?'],
  [owen,'Who appointed him?','Who appointed Owen Kim?'],
  [arun,'When did he join?','When did Arun Shah join?'],
  [arun,'What was their role?','What was Arun Shah’s role?'],
  [rosa,'Who hired her?','Who hired Rosa Diaz?'],
  [rosa,'Who hired her in June?','Who hired Rosa Diaz in June?'],
  [answer('Owen Kim [1]',[{...cedar,text:'Owen\nKim worked here.'}],'extractive'),role,'What was Owen Kim’s role?'],
  [answer('José Silva [1]',[{text:'José Silva joined in June.'}]),role,'What was José Silva’s role?']
]) add('follow-up',[data],q,send(result));
for(const q of ['When did the library open?','What was Owen Kim’s role?','Was she with him?', "She’s new?",'Who was the interim manager?'])
  add('independent',[rosa],q,send(q));
add('ambiguity',[pair],query,ask(...options));
add('ambiguity',[pair],role,ask(...options));
add('ambiguity',[],query,lookup(...options),{sources:[alder,cedar]});
add('ambiguity',[pair],query,send('When did Arun Shah become permanent manager?'),{click:'Arun Shah'});
add('ambiguity',[pair],query,send('When did Arun Shah and Rosa Diaz become permanent manager?'),{click:'Both people'});
add('ambiguity',[pair],query,send(query),{click:'Use original wording'});
for(const data of [
  answer('Owen Kim'),answer('Owen Kim [2]'),answer('Owen Kim [1]',[alder]),
  answer('Owen Kim [1]',[cedar],'abstained'),answer('Owen Kim [1]',[cedar],'offline'),
  answer('Owen Kim [1]',[{text:'Owen Kimball joined.'}])
]) add('unsupported context',[data],role,lookup());
add('switch',[rosa,owen],role,send('What was Owen Kim’s role?'));
add('switch',[owen,rosa],query,send('When did Rosa Diaz become permanent manager?'));
add('switch',[rosa,answer('Unknown',[],'abstained')],query,lookup());
add('isolation',[owen],role,lookup(),{reset:'new'});
add('isolation',[owen],role,lookup(),{reset:'pdf'});
add('isolation',[owen],query,send('When did Arun Shah become permanent manager?'),{reset:'reopen'});
add('isolation',[pair],role,send('What was Arun Shah’s role?'),{remove:'Rosa Diaz'});

// Routing after a predecessor lookup should focus on the interim staff.
const staff=answer('“Leila Ford was the interim manager.” [1] “Owen Kim served as interim manager.” [2]',
  [{...alder,text:'Leila Ford was the interim manager. '+alder.text},cedar],'extractive');
add('role history',[pair],'Who held the position before her?',
  send('Who held the position before Arun Shah and Rosa Diaz?'),{click:'Both people'});
add('role history',[staff],role,ask('Leila Ford','Owen Kim','Both people'));
add('role history',[staff],role,send('What was Owen Kim’s role?'),{click:'Owen Kim'});
add('role history',[staff,owen],'What was his annual salary?',send('What was Owen Kim’s annual salary?'));

async function run(c){
  const nodes={},calls=[];
  function node(tag,style,label){
    return {tag,style,label,children:[],value:'',classList:{remove(){}},
      append(...items){this.children.push(...items)},replaceChildren(){this.children=[]},
      querySelector(tag){return this.children.find(x=>x.tag===tag)},setAttribute(){},
      insertBefore(){},focus(){},addEventListener(){},getBoundingClientRect(){return {top:0,bottom:0}}};
  }
  const $=key=>nodes[key]??=node();
  const env={$,clearTimeout,block:node,out:node(),input:node(),pick:node(),generation:{checked:true},
    modelPicker:{value:'fixture'},doc:{saved:true,document_id:'first'},seq:0,locked:false,
    notice:node(),performance,document:{},window:{scrollBy(){}},busy(v){env.locked=v},
    labelFor(){},showPassages(){},sourcePayload:()=>({document_id:env.doc.document_id}),
    async request(url,opts){
      const body=JSON.parse(opts.body);
      calls.push({url,body});
      const data=answer('No evidence',c.sources||[],'abstained');
      return url==='/ask'?data:{chat:{id:body.chat_id||99,title:'Test',updated:0},
        turn:{original:body.original,search:body.question,seconds:0,data}};
    }};
  code.runInNewContext(vm.createContext(env));
  function restore(id,items){
    env.restoreChats({active:id,chats:[{id,title:'History',updated:0}],
      turns:items.map(data=>({original:'Who was appointed?',search:'Who was appointed?',seconds:0,data}))});
  }
  restore(1,c.history);
  if(c.reset==='new') $('#newChat').onclick();
  if(c.reset==='pdf'){env.doc.document_id='second';env.restoreChats(null)}
  if(c.reset==='reopen') restore(2,[arun]);
  const controls=()=>$('#contextBar').children.filter(n=>n.tag==='button');
  if(c.remove) controls().find(n=>n.label===c.remove+' ×').onclick();
  env.input.value=c.question;
  env.previewContext();
  let pending;
  const submit=()=>$('form').onsubmit({preventDefault(){}});
  $('form').requestSubmit=()=>{pending=submit()};
  if(c.click) controls().find(n=>n.label===c.click).onclick();
  await (pending||submit());
  const choices=controls().filter(n=>['person','both'].includes(n.style)).map(n=>n.label);
  if(!calls.length)return $('#contextBar').hidden?{route:'silent'}:ask(...choices);
  const [{url,body}]=calls;
  if(calls.length!==1||body.document_id!==env.doc.document_id)return {route:'invalid requests'};
  if(url==='/ask'&&body.generate===false&&body.question===c.question&&body.chat_id===undefined)
    return $('#contextBar').hidden?{route:'silent'}:lookup(...choices);
  if(url==='/chat'&&body.generate&&body.original===c.question&&body.chat_id===(c.reset==='reopen'?2:1))
    return send(body.question);
  return {route:'unexpected request'};
}

async function main(){
  const args=process.argv.slice(2);
  if(args.length && (args.length!==2||args[0]!=='--output'))throw Error('Usage: node benchmark_memory.cjs [--output report.json]');
  const groups={},results=[];
  for(const [i,c] of cases.entries()){
    const actual=await run(c);
    const passed=JSON.stringify(actual)===JSON.stringify(c.expected);
    const g=groups[c.group]??={passed:0,total:0};
    g.total++;if(passed)g.passed++;
    results.push({id:i+1,...c,actual,passed});
  }
  const failures=results.filter(r=>!r.passed).map(({id,question,expected,actual})=>({id,question,expected,actual}));
  const summary={passed:results.length-failures.length,total:results.length,groups,failures};
  if(args.length)fs.writeFileSync(args[1],JSON.stringify({summary,results},null,2)+'\n');
  console.log(JSON.stringify(summary,null,2));
}
main().catch(error=>{console.error(error);process.exitCode=1});
