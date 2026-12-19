"""Exercise the monitor's pure event folding with its actual JavaScript."""
from pathlib import Path
import shutil
import subprocess
import unittest


class MonitorLifecycleTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node is required to exercise monitor JavaScript")
    def test_discarded_sent_cancelled_and_stopped_steps(self):
        source = Path(__file__).resolve().parents[1] / "agent/src/angie/ui.js"
        script = r'''
const fs = require('fs');
const assert = require('assert/strict');
const vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
vm.runInThisContext(source.slice(source.indexOf('function stepStatus('), source.indexOf('function render()')));
const decision = {action:'START',frames:2};
const event = (kind, step, extra={}) => ({kind,step_number:step,session_id:'one',...extra});
let steps = collectSteps([
  event('decision',1,{validated_action:decision,proposed_action:{action:'START',frames:1}}),
  event('stale_decision',1,{discarded_action:decision}),
  event('decision',2,{validated_action:decision}),
  event('stale_decision',2,{discarded_action:decision}),
  event('decision',3,{validated_action:decision}),
]);
assert.equal(steps.length,3);
assert.equal(steps.filter(s => stepStatus(s).startsWith('Checking')).length,1);
assert(steps.slice(0,2).every(s => !s.executed_action && stepStatus(s).includes('No input was sent')));
steps = collectSteps([event('decision',1,{proposed_action:{action:'START',frames:1}}),
  event('action_executed',1,{decision}), event('turn',1,{executed_action:decision,outcome:{summary:'Menu'}})]);
assert.equal(steps.length,1);
assert.equal(steps[0].executed_action.frames,2);
assert.equal(steps[0].outcome.summary,'Menu');
steps = collectSteps([event('decision',1),event('decision_cancelled',1,{reason:'Paused',discarded_action:decision})]);
assert(stepStatus(steps[0]).startsWith('Cancelled'));
steps = collectSteps([event('decision',1,{proposed_action:decision}),event('status',1,{status:'STOPPED'})]);
assert.equal(stepStatus(steps[0]),'Session ended. No input was sent.');
steps = collectSteps([event('action_executed',1,{decision}),event('status',1,{status:'STOPPED'})]);
assert(stepStatus(steps[0]).includes('outcome was recorded'));
steps = collectSteps([event('decision',1),{...event('decision',1),session_id:'two'}]);
assert.equal(steps.length,2);
steps = collectSteps([event('status',1,{id:10,status:'STOPPED'}),
  event('observation',2,{id:11,observation:{summary:'Resumed run'}})]);
assert.equal(steps[0].session_ended,false);
'''
        result = subprocess.run([shutil.which("node"), "-e", script, str(source)],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
