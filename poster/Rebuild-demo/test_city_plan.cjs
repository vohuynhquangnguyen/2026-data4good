const fs=require('fs'),assert=require('assert'),dom={nav:{},out:{},badge:{}}
const document={getElementById:k=>dom[k]},localStorage={getItem(){return null},setItem(k,v){this[k]=v}},scrollTo=()=>{}
const src=fs.readFileSync('CivicSignal.html','utf8').split('<script>')[1].split('</script>')[0]
eval(src+`
assert(page===7)
for(let area of areas){change('area',area);assert(dom.out.innerHTML.includes('Compare demand across the city'));assert(!/NaN|undefined/.test(dom.out.innerHTML))}
u.area=areas[7];go(7)
assert(dom.out.innerHTML.includes('13,761'))
for(let i=0;i<5;i++){planningLimits[i]=0;go(i);assert(dom.out.innerHTML.includes('Review slots full'));saveTask();assert(plan.length===i);planningLimits[i]=1;render();saveTask();assert(plan.length===i+1);saveTask();assert(plan.length===i+1)}
go(6);assert(plan.length===5);assert(dom.out.innerHTML.includes('Download plan'));assert(JSON.parse(localStorage.signalReviewSlots).every(x=>x===1))
console.log('PASS: city comparison, all eight areas, five independently enforced review budgets, work plan saved.')
`)
