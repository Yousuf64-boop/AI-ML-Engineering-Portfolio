// Offline contract test. Execute the generated dashboard script against a
// small in-memory DOM stub so the Python and JavaScript results can be compared.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');
const root = path.join(__dirname, '..', 'docs');
const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
const script = html.match(/<script>([\s\S]+?)<\/script>/)[1];
const results = fs.readFileSync(path.join(root, 'results.csv'), 'utf8')
  .trim().split(/\r?\n/).slice(1).map(line => line.split(','));
const nodes = new Map();
const element = () => ({
  children: [], textContent: '', innerHTML: '',
  append(node) { this.children.push(node); },
  setAttribute(k,v) { this[k]=v; }, click() { this.onclick?.(); },
});
for (const [,id] of html.matchAll(/\bid="([a-zA-Z]+)"/g)) {
  assert(!nodes.has(id));
  nodes.set(id,element());
}
const byId = id => nodes.get(id);
byId('mode').value = 'known';
byId('threshold').value = '90';
const tabs = Array.from({length: 4},element);
let csv;
const context = {
  document:{getElementById:byId,querySelectorAll:()=>tabs,createElement:element},
  Blob:class {constructor(data) {csv=data.join('');}},
  URL:{createObjectURL:()=>'',revokeObjectURL:()=>{}},
  setTimeout: fn=>fn(),
};
vm.runInNewContext(script,context);
const format = num => (Number(num)*100).toFixed(1)+'%';
assert.equal(results.length,10);
assert.equal(byId('xaxis').children.length,5);
for(const [offset,swap,auc,accuracy,confidence,coverage,,,acceptedAccuracy,errors] of results) {
  tabs[swap==='True'?2:0].click();
  byId('xaxis').children[Number(offset)*4].click();
  const numbers = byId('stats').innerHTML;
  for(const value of [Number(auc).toFixed(3),format(accuracy),format(confidence),format(coverage)]){
    assert(numbers.includes('>'+value+'<'),value);
  }
  assert(byId('policyResults').innerHTML.includes('>'+errors+'<'));
  assert(byId('policyResults').innerHTML.includes('>'+format(acceptedAccuracy)+'<'));
  byId('save').click();
  const rows = csv.split('\r\n');
  assert.equal(rows.length,361);
  assert(rows[0].endsWith('recorded_label,correct'));
  const matches = rows.slice(1).filter(x=>x.endsWith(',true')).length;
  assert.equal(matches/360, Number(accuracy));
}
byId('mode').value='delayed';
byId('mode').onchange();
assert(!byId('chart').innerHTML.includes('stroke="#c44429"'));
assert(byId('details').innerHTML.includes('Pending'));
assert(byId('policyResults').innerHTML.includes('Pending'));
byId('save').click();
assert.equal(csv.split('\r\n')[0], 'id,offset_px,domain_auc,prediction,confidence,threshold,accepted,prediction_set');
assert(csv.split('\r\n').every(row=>row.split(',').length===8));
byId('mode').value='known';
byId('mode').onchange();
byId('threshold').value='100';
byId('threshold').oninput();
assert(byId('policyResults').innerHTML.includes('No accepted rows'));
byId('back').click();
assert(byId('position').textContent.startsWith('360 / 360'));
byId('next').click();
assert(byId('position').textContent.startsWith('1 / 360'));
console.log('Verified 10 paired report rows, review threshold, navigation and both CSV modes.');
