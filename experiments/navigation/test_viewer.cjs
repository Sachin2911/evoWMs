// Optional, offline Chromium smoke test for a complete or partial results viewer.
'use strict';

const { chromium } = require('playwright-core');
const { pathToFileURL } = require('node:url');
const assert = require('node:assert/strict');
const path = require('node:path');

async function main() {
  const file = path.resolve(process.argv[2]);
  const shots = process.argv[3];
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN || undefined,
    headless: true,
    args: ['--disable-gpu']
  });
  try {
    const errors = [];
    const page = await browser.newPage({ viewport: { width: 1210, height: 900 }, offline: true });
    page.on('pageerror', e => errors.push(e.message));
    page.on('request', req => {
      if (/^https?:/.test(req.url())) errors.push('External request');
    });
    await page.goto(pathToFileURL(file).href);
    assert.equal(await page.locator('tbody tr').count(), 6);
    if (shots) await page.screenshot({ path: path.join(shots, 'desktop.png'), fullPage: true });
    await page.locator('#zoom').click();
    assert.equal(await page.locator('tbody tr').count(), 5);
    assert.equal(await page.locator('tr[data-key="base"]').count(), 0);
    if (shots) await page.screenshot({ path: path.join(shots, 'zoom.png'), fullPage: true });
    await page.locator('#zoom').click();
    if (await page.locator('#panel option[value="confirmation"]:enabled').count()) {
      await page.selectOption('#panel','confirmation');
      await page.selectOption('#predictor','gap');
      await page.selectOption('#rule','keep');
      await page.selectOption('#group','pool');
      await page.selectOption('#checks','5');
      await page.locator('tr[data-key="pool-boundary-5"]').click();
      assert.equal(await page.locator('#details .pair').count(), 2);
      assert.ok((await page.locator('#details').textContent()).includes('144 comparisons'));
      if (await page.locator('.inspect').count()) {
        const [trial] = await Promise.all([
          page.waitForEvent('popup'), page.locator('.inspect').click()
        ]);
        await trial.waitForSelector('#app:not([hidden])', { timeout: 10000 });
        assert.deepEqual(await trial.evaluate(() =>
          ['panel', 'setting', 'rule', 'test'].map(id => document.getElementById(id).value)),
          ['confirmation', 'gap', 'keep', 'pool-boundary-5']);
        await trial.close();
      }
      if (shots) await page.screenshot({ path: path.join(shots, 'paired.png'), fullPage: true });
    }

    const counts = await page.evaluate(() => {
      function select(id, value) {
        const element = document.getElementById(id);
        element.value = value;
        element.dispatchEvent(new Event('change'));
      }
      const options = id => Array.from(document.getElementById(id).options).filter(o => !o.disabled);
      const selected = id => document.getElementById(id).value;
      const seen = new Set();
      const data = JSON.parse(document.getElementById('source').textContent);
      const preservation = data.scores.every(row => row.identical !== undefined);
      function check(keys) {
        const rows = document.querySelectorAll('tbody tr');
        if (!rows.length) throw Error('Empty result set');
        for (const row of rows) {
          row.click();
          const contents = document.querySelector('main').textContent;
          if (!row.classList.contains('selected') || /NaN|undefined/.test(contents)) {
            throw Error('Missing selection or invalid result');
          }
          if (preservation && row.dataset.key !== 'base' && !document.querySelector('#details .preservation')) {
            throw Error('Missing action comparison');
          }
          if (data.trials) {
            const link = new URL(document.querySelector('#details .inspect').href);
            const query = link.searchParams;
            if (!link.pathname.endsWith('/trials.html') || query.get('method') !== row.dataset.key ||
                query.get('panel') !== selected(keys[0]) ||
                query.get('setting') !== selected(keys[0] === 'gridPanel' ? 'budget' : 'predictor') ||
                query.get('rule') !== selected(keys[0] === 'gridPanel' ? 'condition' : 'rule')) {
              throw Error('Mismatched trial link for '+row.dataset.key);
            }
          }
          seen.add([...keys.map(selected), row.dataset.key].join('/'));
        }
      }
      for (const panel of options('panel')) {
        select('panel', panel.value);
        for (const predictor of options('predictor')) {
          select('predictor', predictor.value);
          for (const rule of options('rule')) {
            select('rule', rule.value);
            for (const group of options('group')) {
              select('group', group.value);
              for (const budget of options('checks')) {
                select('checks', budget.value);
                check(['panel', 'predictor', 'rule']);
              }
            }
          }
        }
      }
      document.getElementById('grid').click();
      for (const panel of options('gridPanel')) {
        select('gridPanel', panel.value);
        for (const condition of options('condition')) {
          select('condition', condition.value);
          for (const budget of options('budget')) {
            select('budget', budget.value);
            check(['gridPanel', 'condition', 'budget']);
          }
        }
      }
      return { seen: seen.size, scores: data.scores.length, chapters: data.film.chapters.length };
    });
    assert.equal(counts.seen, counts.scores);
    const film = page.locator('#overview');
    await page.waitForFunction(() => document.querySelector('video').readyState >= 1, null, {timeout: 5000});
    const links = page.locator('#chapters button');
    assert.equal(await links.count(), counts.chapters);
    for (let i = counts.chapters - 1; i >= 0; i--) {
      await links.nth(i).click();
      await page.waitForFunction(
        index => document.querySelectorAll('#chapters button')[index].getAttribute('aria-current') === 'true',
        i, { timeout: 3500 }
      );
      await film.evaluate(v => v.pause());
    }
    await page.setViewportSize({ width: 390, height: 830 });
    if (shots) await page.screenshot({ path: path.join(shots, 'phone.png'), fullPage: true });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
    assert.deepEqual(errors, []);
    console.log('Verified all rows, video chapters, mobile width and offline loading', counts);
  } finally {
    await browser.close();
  }
}
main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
