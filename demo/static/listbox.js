/** A single-select dropdown built on the ui-select-menu markup. */
export function createListbox({ button, list, value, onChange }) {
  const optionNodes = () => [...list.children];
  const close = (refocus = false) => {
    list.hidden = true;
    button.setAttribute('aria-expanded', 'false');
    if (refocus) button.focus();
  };
  const open = () => {
    if (!list.children.length) return;
    list.hidden = false;
    button.setAttribute('aria-expanded', 'true');
    const selected = list.querySelector('[aria-selected="true"]') ?? list.firstElementChild;
    list.scrollTop = selected.offsetTop - (list.clientHeight - selected.offsetHeight) / 2;
    selected.focus();
  };
  const choose = node => {
    if (!node) return;
    close(true);
    onChange(node.dataset.value);
  };

  button.addEventListener('click', () => (list.hidden ? open() : close()));
  button.addEventListener('keydown', event => {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    event.preventDefault();
    open();
  });
  list.addEventListener('click', event => choose(event.target.closest('[role="option"]')));
  list.addEventListener('keydown', event => {
    const nodes = optionNodes();
    const at = nodes.indexOf(document.activeElement);
    const next = {
      ArrowDown: (at + 1) % nodes.length,
      ArrowUp: (at - 1 + nodes.length) % nodes.length,
      Home: 0,
      End: nodes.length - 1,
    }[event.key];
    if (next !== undefined) {
      event.preventDefault();
      nodes[next].focus();
    } else if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      choose(nodes[at]);
    } else if (event.key === 'Escape') {
      event.preventDefault();
      close(true);
    } else if (event.key === 'Tab') {
      close(true);
    }
  });
  document.addEventListener('pointerdown', event => {
    if (!list.hidden && !list.contains(event.target) && !button.contains(event.target)) close();
  });

  return {
    update(options, selected) {
      if (!list.hidden) close(list.contains(document.activeElement));
      value.textContent = options.find(option => option.value === selected)?.label ?? '';
      list.replaceChildren(...options.map(option => {
        const node = document.createElement('li');
        node.className = 'ui-menu-item';
        node.tabIndex = -1;
        node.dataset.value = option.value;
        node.setAttribute('role', 'option');
        node.setAttribute('aria-selected', String(option.value === selected));
        node.append(option.label);
        return node;
      }));
    },
  };
}
