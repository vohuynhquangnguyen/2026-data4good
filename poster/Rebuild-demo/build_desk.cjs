const fs=require('fs'),d=require('./signal.json')
d.totals={}
d.mix=fs.readFileSync('mix-year.csv','utf8').trim().split(/\r?\n/).slice(1).map(line=>{let r=line.split(',');return [r[0],...[2,3,4,7].map(i=>Number(r[i]))]})
for(let r of fs.readFileSync('street_quarters.csv','utf8').trim().split('\n').slice(1)){let a=r.split(',');d.totals[a.at(-3)]=Number(a.at(-4))}
let history=fs.readFileSync('clean_park_months.csv','utf8').trim().split('\n').slice(1)
for (let [i,row] of d.park.entries()){
 let m=history[i].split(',')
 if(row[1]!==m[0]||row[0]!==m.at(-2))throw Error('park order')
 row.push(+m[1]);d.totals[row[0]]=+m[13];row[2]=+m[15]
}
let s=fs.readFileSync('desk.html','utf8').replace('@@',()=>JSON.stringify(d).replaceAll('<','\\u003c'))
new Function(s.split('<script>')[1].split('</script>')[0])
fs.writeFileSync('CivicSignal.html',s)
