"""Offline regression checks for the standalone ASCII student. Run with python -I -S test_bit.py."""
import base64
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

HERE=Path(__file__).resolve().parent
SCRIPT=HERE/'bit.py'
m=runpy.run_path(str(SCRIPT))
reply=m['reply']

class BinaryStudent(unittest.TestCase):
    def test_ascii_and_signs(self):
        src=SCRIPT.read_bytes()
        self.assertTrue(all(b==10 or 32<=b<127 for b in src))
        bits=bin(int.from_bytes(base64.b85decode(m['s'])))[3:]
        self.assertEqual(len(bits),18820)
        enc=[w for a in [*m['E'],*m['A'],*m['B'],m['U'],*m['R']] for w in a]
        self.assertEqual(set(enc),{-1,1})
        self.assertEqual(len(enc),7040)
        self.assertEqual(bits[:7040],''.join(str((w+1)//2) for w in enc))
        self.assertEqual(bits[7040:],''.join(f'{v:076b}' for k in 'CLFO' for v in m[k]))
        self.assertEqual(list(m['J']),[])

    def test_decoder(self):
        # Reference signed dot products against the compact popcount implementation.
        V=m['V']
        corpus=(HERE/'lily_train.txt').read_text('ascii').splitlines()
        text={line.split('\t')[1] for line in corpus}
        targets=sorted(text|{'hello, $!',"you're $!",'nice to meet you, $!'})
        signs=lambda v:[2*int(b)-1 for b in f'{v:076b}']
        from math import sumprod
        output=[signs(v) for v in m['O']]
        self.assertEqual(len(m['C']),56)
        for c,target in zip(m['C'],sorted(targets,key=lambda a:'$' in a)):
            self.assertNotIn(target,SCRIPT.read_text('ascii'))
            j=V.index('\n')
            result=''
            for p in m['L']:
                z=[(a+b)*e+a*b for a,b,e in zip(signs(c),signs(p),signs(m['F'][j]))]
                slow=max(range(33),key=lambda i:sumprod(z,output[i]))
                mask=~((c^p)|(c^m['F'][j]))
                j=max(range(33),key=lambda i:4*(mask&m['O'][i]).bit_count()-m['O'][i].bit_count())
                self.assertEqual(slow,j)
                if V[j]=='\n':break
                result+=V[j]
            self.assertEqual(V[j],'\n')
            self.assertEqual(result,target)

    def test_context(self):
        self.assertEqual(reply('I like cats.'),'i love their tiny purrs!')
        self.assertEqual(reply("I’m scared of cats."),"hold my hand. i'm here.")
        self.assertEqual(reply("Tell me a story, not a joke."),'a seed sneezed. a forest grew!')
        self.assertEqual(reply("Tell me a joke, not a story."),'what do frogs eat? french flies!')
        self.assertEqual(reply("I don't want a joke."),"that's okay. maybe later!")
        self.assertEqual(reply("hello how are you"),"i'm happy as a bee!")
        self.assertEqual(reply(''),"i'm here. tell me more!")
        self.assertEqual(reply("what is my name"),"what should i call you?")

    def test_cli(self):
        p=subprocess.run([sys.executable,'-I','-S','-B',str(SCRIPT)],check=True,text=True,capture_output=True,
                         input="Call me Ada\nWhat is my name?\nHello\nMy name is Kai\nWhat is my name?\n\n")
        self.assertEqual(p.stdout,"> Lily> nice to meet you, Ada!\n> Lily> you're Ada!\n> Lily> hello, Ada!\n> Lily> nice to meet you, Kai!\n> Lily> you're Kai!\n> ")
if __name__=='__main__':unittest.main()
