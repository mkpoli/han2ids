/* The IDS operand grammar, shared by the page and the decoder worker.
   Mirrors src/han2ids/grammar.py. */

export const IDC = /[⿰-⿿〾㇯]/;

export const ARITY = {
  '⿰': 2, '⿱': 2, '⿲': 3, '⿳': 3, '⿴': 2, '⿵': 2, '⿶': 2, '⿷': 2,
  '⿸': 2, '⿹': 2, '⿺': 2, '⿻': 2, '⿼': 2, '⿽': 2, '㇯': 2,
  '⿾': 1, '⿿': 1, '〾': 1,
};

/** Operand count for a bare or parameterized IDC operator (e.g. '⿻' or '⿻[1:]'). */
export function operatorArity(token) {
  if (ARITY[token]) return ARITY[token];
  if (token && token.length > 3 && ARITY[token[0]] && token[1] === '[' && token.endsWith(']')) {
    return ARITY[token[0]];
  }
  return null;
}

/** Fill one operand slot and push an operator's operands. False when no slot was open. */
export function advance(stack, char) {
  while (stack.length && stack[stack.length - 1] === 0) stack.pop();
  if (!stack.length) return false;
  stack[stack.length - 1] -= 1;
  const arity = operatorArity(char);
  if (arity) stack.push(arity);
  while (stack.length && stack[stack.length - 1] === 0) stack.pop();
  return true;
}

const SELECTOR = /[\u{FE00}-\u{FE0F}\u{E0100}-\u{E01EF}]/u;
/* A component no code point names: BabelStone's {53}, CHISE's &CDP-8964;, zi.tools' #(-𠃌㇉), or parameterized IDC ⿻[1:]. */
const UNENCODED = /[⿰-⿿〾㇯]\[[^\[\]]+\]|\{\d+\}|&[A-Za-z0-9+_-]+;|#\([^()]+\)/uy;

/** Tokens of a sequence: one per character or unencoded component, with variation selectors kept on their base. */
export function split(text) {
  const tokens = [];
  for (let at = 0; at < text.length;) {
    UNENCODED.lastIndex = at;
    const component = UNENCODED.exec(text);
    if (component) { tokens.push(component[0]); at = UNENCODED.lastIndex; continue; }
    const char = String.fromCodePoint(text.codePointAt(at));
    at += char.length;
    if (tokens.length && SELECTOR.test(char)) tokens[tokens.length - 1] += char;
    else tokens.push(char);
  }
  return tokens;
}

/** The reading with each printed form replaced by the component that stands for it. */
export function unify(text, forms = {}) {
  return split(text).map(token => forms[token] ?? token.replace(SELECTOR, '')).join('');
}

/* Mirrors ZITOOLS_CANONICAL_COMPONENTS in src/han2ids/dialects.py. */
export const ZITOOLS_CANONICAL_COMPONENTS = {
  '㇒': '丿', '㐅': '乂', '⺄': '㇈', '𤣩': '王', '牜': '牛', '𩙿': '飠',
  '𠆢': '人', '𠘨': '几', '⺮': '𥫗', '⺗': '㣺', '⻌': '辶', '⻍': '辶',
  '⻎': '辶', '⻖': '阝', '⻏': '阝', '⻕': '阝', '⺡': '氵', '⺨': '犭',
  '⺾': '艹', '⺍': '⺌', '⺐': '尢', '⺳': '罒', '⻂': '衤', '⻃': '覀',
  '⻊': '足', '⻗': '雨', '⻟': '飠', '⻠': '飠', '⻡': '食', '⻣': '骨',
  '⻤': '鬼',
};

const BRACKET_SUFFIX = /\[[^\[\]]+\]$/;
const STROKE_CHAIN = /^#\([^()]+\)$/;
const ENTITY_OR_BRACE = /^(&[A-Za-z0-9+_-]+;|\{[^{}]+\})$/;

/** Normalize an IDS sequence into the requested output dialect ('zitools', 'babelstone', 'unicode', 'raw'). */
export function normalizeDialect(text, dialect = 'raw', forms = {}) {
  if (!text || dialect === 'raw') return text;
  const base = unify(text, forms);
  if (dialect === 'unified') return base;
  return split(base).map(token => {
    const isOp = operatorArity(token) !== null;
    if (dialect === 'zitools') {
      if (isOp || STROKE_CHAIN.test(token)) return token;
      if (ENTITY_OR_BRACE.test(token)) return '？';
      return ZITOOLS_CANONICAL_COMPONENTS[token] ?? token;
    }
    if (dialect === 'babelstone' || dialect === 'unicode') {
      if (isOp) return token.replace(BRACKET_SUFFIX, '');
      if (STROKE_CHAIN.test(token)) return '？';
      return token;
    }
    return token;
  }).join('');
}

/** Whether the text is a complete sequence: an operator first, every slot filled, none left over. */
export function validIds(text) {
  if (!text || !ARITY[[...text][0]]) return false;
  const stack = [1];
  for (const token of split(text)) {
    if (token.length > 1 && ARITY[token[0]] && operatorArity(token) === null) return false;
    if (!advance(stack, token)) return false;
  }
  return stack.length === 0;
}
