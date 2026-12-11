import { readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { parseArgs } from 'node:util';

const mainBlocks = new Set(['main', 'repeat', 'seeds']);
const outcomes = ['flagged', 'separable-unflagged', 'inverted', 'evaded', 'mixed', 'undefined'];
const collapseThreshold = 0.15;
const lastRound = 100;

function readCsv(path, requiredColumns) {
  const source = readFileSync(path, 'utf8').replace(/^\uFEFF/, '').replace(/\r\n/g, '\n');
  const rows = [];
  let row = [];
  let field = '';
  let quoted = false;

  for (let index = 0; index < source.length; index++) {
    const character = source[index];
    if (character === '"') {
      if (quoted && source[index + 1] === '"') {
        field += '"';
        index++;
      } else {
        quoted = !quoted;
      }
    } else if (!quoted && (character === ',' || character === '\n')) {
      row.push(field);
      field = '';
      if (character === '\n') {
        rows.push(row);
        row = [];
      }
    } else {
      field += character;
    }
  }
  if (quoted) throw new Error(`${path} has an unterminated quoted field`);
  if (row.length || field.length) rows.push([...row, field]);

  const header = rows.shift() ?? [];
  for (const name of requiredColumns) {
    if (!header.includes(name)) throw new Error(`${path} is missing the ${name} column`);
  }
  return rows.filter(cells => cells.some(cell => cell !== '')).map((cells, index) => {
    if (cells.length !== header.length) throw new Error(`${path} has an invalid record ${index + 2}`);
    return Object.fromEntries(header.map((name, column) => [name, cells[column]]));
  });
}

function number(value) {
  if (value == null || String(value).trim() === '') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function mean(values) {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

function gap(reference, accuracy) {
  const value = number(reference);
  return value === null ? null : 100 * (value - accuracy);
}

function vote(outcomesByRun) {
  const ranked = Object.entries(outcomesByRun).sort((left, right) => right[1] - left[1]);
  if (ranked.length === 0) return 'undefined';
  if (ranked.length > 1 && ranked[0][1] === ranked[1][1]) return 'mixed';
  return ranked[0][0];
}

function summarize(runRows, detectorRows) {
  const runs = new Map(runRows.map(row => [row.run_id, row]));
  if (runs.size !== runRows.length) throw new Error('Duplicate run ID in the run summary');

  const cells = new Map();
  const conditions = new Map();
  const collapsedRuns = new Set();
  const recordedDetectors = new Set();

  for (const row of detectorRows) {
    if (!mainBlocks.has(row.block) || row.enforce) continue;
    const detectorKey = JSON.stringify([row.run_id, row.detector]);
    if (recordedDetectors.has(detectorKey)) {
      throw new Error(`Duplicate detector record for ${row.run_id} and ${row.detector}`);
    }
    recordedDetectors.add(detectorKey);
    const run = runs.get(row.run_id);
    if (!run) throw new Error(`No run summary for ${row.run_id}`);
    const accuracy = number(run.accuracy);
    const collapsed = accuracy !== null && accuracy < collapseThreshold;
    if (collapsed) collapsedRuns.add(row.run_id);

    const condition = [row.dataset, row.split, row.behavior];
    const conditionKey = JSON.stringify(condition);
    if (!conditions.has(conditionKey)) conditions.set(conditionKey, new Set());
    conditions.get(conditionKey).add(row.run_id);

    const key = JSON.stringify([...condition, row.detector]);
    if (!cells.has(key)) {
      cells.set(key, {
        dataset: row.dataset, split: row.split, configuration: row.behavior,
        detector: row.detector, outcomesByRun: {}, confirmed: 0, riders: 0,
      });
    }
    const cell = cells.get(key);
    if (!collapsed && outcomes.slice(0, 4).includes(row.outcome)) {
      cell.outcomesByRun[row.outcome] = (cell.outcomesByRun[row.outcome] ?? 0) + 1;
    }
    const confirmed = number(row.confirmed);
    const riders = number(row.riders);
    if (confirmed !== null && riders !== null) {
      cell.confirmed += confirmed;
      cell.riders += riders;
    }
  }

  const counts = Object.fromEntries(outcomes.map(outcome => [outcome, 0]));
  const detectorCells = Array.from(cells.values(), cell => {
    const outcome = vote(cell.outcomesByRun);
    counts[outcome]++;
    return { ...cell, outcome };
  });

  const accuracy = Array.from(conditions, ([key, runIds]) => {
    const [dataset, split, configuration] = JSON.parse(key);
    const endpoints = [...runIds].map(id => runs.get(id)).filter(run => {
      return number(run.accuracy) !== null && !collapsedRuns.has(run.run_id);
    });
    return {
      dataset, split, configuration, runs: runIds.size, completedEndpoints: endpoints.length,
      meanAccuracy: mean(endpoints.map(row => number(row.accuracy))),
      meanAllHonestGapPP: mean(endpoints.map(row => gap(row.all_honest_accuracy, number(row.accuracy)))
        .filter(value => value !== null)),
      meanOracleGapPP: mean(endpoints.map(row => gap(row.oracle_accuracy, number(row.accuracy)))
        .filter(value => value !== null)),
    };
  });
  return { counts, detectorCells, accuracy, collapsedRuns: [...collapsedRuns].sort() };
}

function lossSummary(name, rows) {
  const selected = rows.map(row => ({ round: number(row.round), loss: row.loss }))
    .filter(row => row.round !== null && row.round >= 1 && row.round <= lastRound)
    .sort((left, right) => left.round - right.round);
  const firstNonfinite = selected.find(row => /^(?:nan|[+-]?inf(?:inity)?)$/i.test(String(row.loss).trim()));
  if (firstNonfinite) return { name, status: 'nonfinite', firstNonfiniteRound: firstNonfinite.round };

  const finite = selected.map(row => ({ round: row.round, loss: number(row.loss) }))
    .filter(row => row.loss !== null);
  const endpoint = finite.find(row => row.round === lastRound);
  if (!endpoint) return { name, status: 'missing-endpoint' };
  const minimum = finite.reduce((lowest, row) => row.loss < lowest.loss ? row : lowest);
  return {
    name, status: 'completed', round100Loss: endpoint.loss, minimumLoss: minimum.loss,
    minimumRound: minimum.round,
    relativeRise: minimum.loss > 0 ? (endpoint.loss - minimum.loss) / minimum.loss : null,
  };
}

function demo() {
  const runs = [
    { run_id: 'example-1', accuracy: 0.84, all_honest_accuracy: 0.85, oracle_accuracy: 0.83 },
    { run_id: 'example-2', accuracy: 0.85, all_honest_accuracy: 0.86, oracle_accuracy: 0.84 },
    { run_id: 'example-3', accuracy: 0.10, all_honest_accuracy: 0.85, oracle_accuracy: 0.83 },
  ];
  const detectors = ['flagged', 'inverted', 'undefined'].map((outcome, index) => ({
    run_id: runs[index].run_id, block: 'main', dataset: 'example', split: 'illustrative',
    behavior: 'configuration-a', detector: 'detector-a', outcome, confirmed: index, riders: 10,
  }));
  return {
    ...summarize(runs, detectors),
    stability: [lossSummary('example-1', [{ round: 1, loss: 1.2 }, { round: 60, loss: 0.6 },
      { round: 100, loss: 0.9 }])],
  };
}

function main() {
  const { values: options } = parseArgs({ options: {
    detectors: { type: 'string' }, runs: { type: 'string' }, curve: { type: 'string', multiple: true },
    demo: { type: 'boolean' }, help: { type: 'boolean', short: 'h' },
  } });
  if (options.help) {
    console.log('Usage: node evaluate.mjs --detectors FILE --runs FILE [--curve FILE] or --demo');
    return;
  }
  if (options.demo) {
    console.log(JSON.stringify(demo(), null, 2));
    return;
  }
  if (!options.detectors || !options.runs) throw new Error('Provide --detectors and --runs, or use --demo');

  const detectors = readCsv(options.detectors, ['run_id', 'block', 'dataset', 'split', 'behavior',
    'enforce', 'detector', 'outcome', 'confirmed', 'riders']);
  const runs = readCsv(options.runs, ['run_id', 'accuracy', 'all_honest_accuracy', 'oracle_accuracy']);
  const stability = (options.curve ?? []).map(path => lossSummary(basename(path), readCsv(path, ['round', 'loss'])));
  console.log(JSON.stringify({ ...summarize(runs, detectors), stability }, null, 2));
}

try {
  main();
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
