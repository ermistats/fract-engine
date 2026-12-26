import assert from 'node:assert/strict';
import { test } from 'node:test';
import { checks } from '../src/verify.ts';

for (const c of checks.harmony()) test(`${c.group}: ${c.claim}`, () => assert.ok(c.pass, `want ${c.expected}, got ${c.got}`));
