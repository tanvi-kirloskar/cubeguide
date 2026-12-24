import './styles.css';
import { PHASE_0_EXPERIMENTS, type ExperimentSummary } from './core';
import {
  mountCaptureLab,
  type CaptureLabHandle,
} from '../experiments/e1-detection/capture-lab/capture-lab-ui';

type AppView = 'overview' | 'capture-lab';

function createElement<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  textContent?: string,
): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  if (className !== undefined) {
    element.className = className;
  }
  if (textContent !== undefined) {
    element.textContent = textContent;
  }
  return element;
}

function renderExperimentCard(experiment: ExperimentSummary): HTMLElement {
  const card = createElement('article', 'experiment-card');
  card.setAttribute('data-experiment-id', experiment.id);

  const header = createElement('div', 'card-header');
  const title = createElement('h2', undefined, `${experiment.id} — ${experiment.title}`);
  const status = createElement(
    'span',
    'status-pill',
    `Status: ${experiment.statusLabel}`,
  );
  header.append(title, status);

  const summary = createElement('p', 'experiment-summary', experiment.summary);

  const metaList = createElement('dl', 'meta-list');

  const inputsTerm = createElement('dt', undefined, 'Planned Inputs');
  const inputsValue = createElement('dd', undefined, experiment.plannedInputs);

  const gateTerm = createElement('dt', undefined, 'Evaluation Gate');
  const gateValue = createElement('dd', undefined, experiment.provisionalGate);

  metaList.append(inputsTerm, inputsValue, gateTerm, gateValue);
  card.append(header, summary, metaList);

  return card;
}

function renderDashboard(root: HTMLElement): void {
  const shell = createElement('main', 'lab-shell');

  const header = createElement('header', 'lab-header');
  header.append(
    createElement(
      'span',
      'phase-badge',
      'Phase 0 — Technical Feasibility & De-risking',
    ),
    createElement('h1', undefined, 'CubeGuide'),
    createElement('p', 'lab-subtitle', 'Computer Vision Feasibility Lab'),
    createElement(
      'p',
      'lab-intro',
      'This engineering dashboard tracks CubeGuide Phase 0 de-risking spikes before product implementation begins. Because a physical cube is not yet available, initial experiments will use recorded images, public datasets, and synthetic fixtures.',
    ),
  );

  const grid = createElement('section', 'experiment-grid');
  grid.setAttribute('aria-label', 'Phase 0 Feasibility Experiments');
  for (const experiment of PHASE_0_EXPERIMENTS) {
    grid.append(renderExperimentCard(experiment));
  }

  const infoPanel = createElement('section', 'info-panel');
  infoPanel.append(createElement('h2', undefined, 'Phase 0 Engineering Constraints'));
  const constraints = createElement('ul', 'constraints-list');
  const constraintItems = [
    'Client-side browser execution using strict vanilla TypeScript and Vite.',
    'No backend, database, cloud services, or deep-learning frameworks in Phase 0.',
    'E1 (detection/tracking) and E2 (colour recognition) remain independently testable.',
    'No accuracy, dataset, or tracking claims are recorded until measured and logged.',
  ];
  for (const item of constraintItems) {
    constraints.append(createElement('li', undefined, item));
  }
  infoPanel.append(constraints);

  const footer = createElement('footer', 'lab-footer');
  footer.append(
    createElement('span', undefined, 'Task 0.1 — Engineering Foundation'),
    createElement('span', undefined, 'Docs: docs/phase-0/README.md'),
  );

  shell.append(header, grid, infoPanel, footer);
  root.replaceChildren(shell);
}

function renderApp(root: HTMLElement): void {
  let activeView: AppView = 'overview';
  let captureLabHandle: CaptureLabHandle | null = null;

  const nav = createElement('nav', 'top-nav');
  nav.setAttribute('aria-label', 'CubeGuide Views');
  const brand = createElement('span', 'top-nav-brand', 'CubeGuide');
  const btnOverview = createElement('button', 'nav-tab is-active', 'Overview');
  const btnCaptureLab = createElement('button', 'nav-tab', 'Capture Lab');
  btnOverview.type = 'button';
  btnCaptureLab.type = 'button';
  const tabGroup = createElement('div', 'nav-tabs');
  tabGroup.append(btnOverview, btnCaptureLab);
  nav.append(brand, tabGroup);

  const viewHost = createElement('div', 'view-host');
  root.replaceChildren(nav, viewHost);

  const showView = (next: AppView): void => {
    if (next === activeView) {
      return;
    }
    if (activeView === 'capture-lab' && captureLabHandle !== null) {
      if (
        captureLabHandle.isDirty() &&
        !window.confirm('You have unsaved annotations. Leave Capture Lab and discard them?')
      ) {
        return;
      }
      captureLabHandle.dispose();
      captureLabHandle = null;
    }
    activeView = next;
    btnOverview.classList.toggle('is-active', next === 'overview');
    btnCaptureLab.classList.toggle('is-active', next === 'capture-lab');

    if (next === 'overview') {
      renderDashboard(viewHost);
    } else {
      captureLabHandle = mountCaptureLab(viewHost);
    }
  };

  btnOverview.addEventListener('click', () => showView('overview'));
  btnCaptureLab.addEventListener('click', () => showView('capture-lab'));

  renderDashboard(viewHost);
}

const appRoot = document.querySelector<HTMLElement>('#app');
if (appRoot === null) {
  throw new Error('Could not find #app mount element in index.html.');
}

renderApp(appRoot);
