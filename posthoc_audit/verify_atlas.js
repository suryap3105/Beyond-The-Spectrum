/* Exercise the offline appendix with a minimal document fixture. No external input. */
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const page=fs.readFileSync(__dirname+'/Error_atlas.html','utf8');
const source=page.split('<script>')[1].split('</script>')[0];
const env={assert,document:{getElementById(id){return this[id] ||= {showModal(){}}}}};
vm.runInNewContext(source+String.raw`
assert.match($('count').textContent,/120 rows · 85 parents/);
for(let i=0;i<views.length;i++){
  change(i);
  assert.ok(!$('grid').innerHTML.includes('undefined'));
  assert.ok(!$('grid').innerHTML.includes('NaN'));
  assert.ok($('grid').innerHTML.includes('<td'));
  for(const k of cols){sort=k;draw()}
  if(cols.includes('oid')){
    for(const r of current){
      profile(r);
      let text=$('profile').innerHTML;
      assert.ok(text.includes(r.oid));
      assert.ok(!text.includes('undefined')&&!text.includes('NaN'));
      if(r.label==='SN IIb')assert.equal(text.split('Ib reference').length-1,r.selected_count);
    }
  }
}
change(2);filter={budget:'primary',cohort:'G7',in_only:'C2',versus:'P0'};draw();assert.equal($('count').textContent,'7 rows · 7 parents');
change(5);filter.selected_count='0';draw();assert.equal($('count').textContent,'80 rows · 80 parents');
change(1);filter.budget='secondary_50';draw();assert.equal($('count').textContent,'17 rows · 17 parents');
`,env,{timeout:30000});
console.log('Exploratory post hoc atlas passed all ten views, object profiles, sorts and filters.');
