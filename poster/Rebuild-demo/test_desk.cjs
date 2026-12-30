const fs=require('fs'),assert=require('assert')
const dom={nav:{},out:{},badge:{}}
const document={getElementById:k=>dom[k]},localStorage={getItem(){return null},setItem(k,v){this.v=v}},scrollTo=()=>{}
let s=fs.readFileSync('CivicSignal.html','utf8').split('<script>')[1].split('</script>')[0]
eval(s+`
for(let i=0;i<=6;i++){go(i);assert(dom.out.innerHTML.includes('<h1>'));if(i<5){saveTask();assert(plan.at(-1).module===names[i])}}
go(6);assert(plan.length===5);update(0,'note','<pre>');render();assert(dom.out.innerHTML.includes('&lt;pre&gt;'))
function check(s){assert(!s.match(/undefined|NaN|Infinity/))}
let checks=0
go(0);actual=true;for(u.code of Object.keys(d.codes))for(u.line of Object.keys(L))for(u.time of Object.keys(T)){check(priority());checks++}
console.log(checks,'priority combinations')
go(1);actual=true;for(u.day of unique(d.shift))for(u.shift of unique(d.shift,2)){check(workforce());checks++}
go(2);actual=true;for(u.month of unique(d.park))for(u.method of Object.keys(methods))for(u.parks of ['3','5','10']){check(sites(true));checks++}
for(let n of [3,5,10]){let v=rotation('2025',n);console.log('rotate',n,v.count,v.covered)}
go(3);actual=true;for(u.quarter of unique(d.road))for(u.roads of ['3','5','10','15']){check(sites(false));checks++}
go(4);actual=true;for(let r of d.care){[u.month,u.area,u.part]=r;u.part=String(u.part);assert(Math.abs(r[3]-predict(d.careFit,d.careX[r.slice(0,3).join('|')]))<.001);for(u.extra of ['0','10','50']){check(care());checks++}}
for(let r of d.park)assert(Math.abs(predict(d.parkFit,d.parkX[r[0]+'|'+r[1]])-r[2])<.00001)
console.log('PASS',checks,'scenario checks. Plans, input changes, forecast reproduction and simulated outcomes.')
`)
