"""Builds revision/verification/verify_B.html with the detection judgements (task B) only, from verify.html.
Results are stored in the browser under the same key and exported as verification_results.json in the same format."""
import io, json, re
src = 'revision/verification/verify.html'
s = io.open(src, encoding='utf-8').read()
a = s.index('const ITEMS = ') + len('const ITEMS = ')
b = s.index('];', a) + 1
items = [it for it in json.loads(s[a:b]) if it['task'] == 'B']
s = s[:a] + json.dumps(items) + s[b:]
s = s.replace('<title>Visual verification</title>', '<title>Detection check</title>')
s = s.replace('<b>Visual verification</b>', '<b>Detection check</b>')
s = re.sub(r'Item \$\{idx\+1\}/\$\{ITEMS\.length\}[^`]*`', 'Item ${idx+1}/${ITEMS.length}, judged ${db}/${b.length}`', s)
io.open('revision/verification/verify_B.html', 'w', encoding='utf-8').write(s)
print(len(items), 'items written')
