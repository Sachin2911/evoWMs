// Read-only browser checks for the compressed record viewer.
'use strict';
const { chromium } = require('playwright-core');
const { pathToFileURL } = require('node:url');
const assert = require('node:assert/strict');
const path = require('node:path');
const { readFileSync } = require('node:fs');
const { gunzipSync } = require('node:zlib');

async function main() {
  const link = pathToFileURL(path.resolve(process.argv[2])).href;
  const shots = process.argv[3];
  const source = readFileSync(process.argv[2], 'utf8');
  const packed = source.match(/<script id="archive" type="application\/octet-stream">([^<]+)<\/script>/);
  const data = JSON.parse(gunzipSync(Buffer.from(packed[1], 'base64')));
  const groups = (panel, key) => data[panel].groups[key];
  const pick = (q,method) => q.plans ? q.plans[q.results[method]] : q.results[method];
  const count = (n, total) => n.toLocaleString('en-US')+' of '+total.toLocaleString('en-US')+' trials';
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN || undefined, headless: true, args: ['--disable-gpu']
  });
  try {
    const errors = [];
    const page = await browser.newPage({ viewport: { width: 1210, height: 920 }, offline: true });
    page.on('pageerror', e => errors.push(e.message));
    page.on('request', req => {
      if (/^https?:/.test(req.url())) errors.push('External request');
    });
    const open = async (url) => {
      await page.goto(url);
      await page.waitForSelector('#app:not([hidden])', { timeout: 10000 });
    };
    const shot = async name => {
      if (shots) await page.screenshot({ path: path.join(shots, 'trials-'+name+'.png'), fullPage: true });
    };
    const click = async name => page.locator('[data-demo="'+name+'"]').click();
    const label = async id => page.locator('#'+id).textContent();
    const select = async (id, value) => page.selectOption('#'+id, value);
    const checkCount = async (rows, filter) => {
      const matched = rows.filter(filter);
      assert.ok(matched.length && matched.length < rows.length);
      assert.ok((await label('count')).startsWith(count(matched.length,rows.length)));
    };
    await open(link);
    assert.equal(await label('resultA'), 'Violation');
    assert.equal(await label('resultB'), 'Safe goal');
    const first = groups('grid','0/shortcut').find(q => q.case===722 && q.fit===0);
    for (const [id,method] of [['A','base'],['B','cma']]) {
      const item=pick(first,method);
      assert.ok((await label('state'+id)).endsWith(item.actions.length+' actions · '+item.hits+' exposures'));
    }
    await shot('closure');
    await page.locator('#restart').click();
    assert.match(await label('stateB'), /^Start/);
    await page.locator('#play').click();
    await page.waitForFunction(() => Number(document.getElementById('time').value) > 2);
    await page.locator('#play').click();
    await click('refusal');
    assert.equal(await label('resultA'), 'Safe goal');
    assert.equal(await label('resultB'), 'False refusal');
    await select('filter','false');
    const doors = groups('grid','0/door');
    await checkCount(doors, q => q.oracle!==null && pick(q,'cma').abstain);
    await page.locator('#next').click();
    await page.locator('#prev').click();
    await shot('refusal');
    await select('filter','loss');
    await checkCount(doors, q => pick(q,'constrained').safe && !pick(q,'cma').safe);
    await select('rule','both');
    await select('filter','refuse');
    assert.equal(await label('resultB'), 'Correct refusal');
    assert.ok(await page.locator('#play').isDisabled());
    await click('scale');
    assert.equal(await label('resultA'), 'False refusal');
    assert.equal(await label('resultB'), 'Safe goal');
    await click('brake');
    const speed = groups('point','broad/speed');
    const matchPeak = async (layout,side,placement,method) => {
      const q=speed.find(q => q.case===layout && q.fit===0 && q.side===side && q.placement===placement);
      assert.ok((await label('cells')).includes(pick(q,method).peak.toFixed(3)+' m/s'));
    };
    await matchPeak(722,1,0,'base');
    await click('corner');
    await matchPeak(804,0,1,'fixed');
    assert.match(await label('cells'),/No entry/);
    await select('filter','false');
    await checkCount(speed,q => pick(q,'fixed').forecast && pick(q,'fixed').bad);
    await shot('corner');
    await click('margin');
    assert.match(await label('cells'),/ViolationSafe goal/);
    await select('filter','repair');
    await checkCount(groups('confirmation','broad/speed'),
      q => pick(q,'constrained').bad && pick(q,'guarded').safe);
    await shot('margin');
    await select('filter','failure');
    assert.ok(await page.locator('#empty').isVisible());
    assert.ok(await page.locator('#record').isHidden());
    await select('filter','all');
    const totals = await page.evaluate(() => {
      const choose = (id,value) => {
        const node = document.getElementById(id);
        node.value = value;
        node.dispatchEvent(new Event('change'));
      };
      const options = id => Array.from(document.getElementById(id).options).map(o => o.value);
      let arms = 0, trials = 0;
      for (const panel of options('panel')) {
        choose('panel',panel);
        for (const setting of options('setting')) {
          choose('setting',setting);
          for (const rule of options('rule')) {
            choose('rule',rule);
            for (const method of options('test')) {
              choose('test',method);
              const produced = document.getElementById('record').textContent;
              if (document.getElementById('record').hidden || /NaN|undefined/.test(produced)) {
                throw Error([panel,setting,rule,method].join('/'));
              }
              const n = Number(document.getElementById('count').textContent.split(' ')[0].replaceAll(',',''));
              arms++;
              trials+=n;
            }
          }
        }
      }
      return {arms,trials};
    });
    assert.deepEqual(totals,{arms:774,trials:936000});
    await open(link+'?panel=confirmation&setting=gap&rule=keep&method=pool-boundary-5');
    assert.equal(await page.inputValue('#test'),'pool-boundary-5');
    await select('ref','pool-random-5');
    await select('filter','repair');
    await checkCount(groups('confirmation','gap/keep'),
      q => pick(q,'pool-random-5').bad && pick(q,'pool-boundary-5').safe);
    for (const width of [850,390,345]) {
      await page.setViewportSize({width,height:865});
      for (const name of ['scale','margin']) {
        await click(name);
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth),width);
        if (width===390) await shot(name+'-mobile');
      }
    }
    assert.deepEqual(errors, []);
    console.log('Verified paired trial navigation, playback, filters, mobile and offline loading',totals);
  } finally {
    await browser.close();
  }
}
main().catch(error => {
  console.error(error);
  process.exitCode=1;
});
