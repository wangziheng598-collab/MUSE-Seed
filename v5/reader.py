"""Pure Python reader for a frozen experimental protocol. Needs no neural weights."""
import json
from pathlib import Path

def tree():
    return json.loads(Path(__file__).with_name('protocol.json').read_text())

def diagnose(node, read):
    route=[]
    while 'test' in node:
        value=read(node['test'])
        if value not in (0,1):raise ValueError('Reading must be 0 or 1')
        route.append([node['test'],int(value)])
        node=node['drop' if value else 'normal']
    return node['faults'],route

if __name__=='__main__':
    def read(s):
        return int(input(f'Reset the virtual actuator. Run {s}. Normal = 0, drop = 1: '))
    faults,route=diagnose(tree(),read)
    print('Inferred pairs:',faults,'Tests:',len(route))
