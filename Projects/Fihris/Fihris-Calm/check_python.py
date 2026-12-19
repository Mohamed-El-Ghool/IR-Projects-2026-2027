import math,unittest
from search_python import SearchEngine

class RetrievalTests(unittest.TestCase):
    def test_manual_cosine(self):
        docs=[{'id':str(i),'title':'','url':'','text':t} for i,t in enumerate(['cat cat dog','dog bird','fish'])]
        engine=SearchEngine(docs,stemming=False,remove_stops=False)
        result=engine.search('cat')
        a=(1+math.log10(2))*math.log(3);b=math.log(3/2)
        self.assertEqual(result[0]['id'],'0');self.assertAlmostEqual(result[0]['score'],a/math.hypot(a,b))
        self.assertEqual(engine.search('unknown'),[]);self.assertEqual(engine.search(''),[])
    def test_stemming_and_common_terms(self):
        docs=[{'id':str(i),'title':'','url':'','text':t} for i,t in enumerate(['running quickly','swimming slowly','database records'])]
        engine=SearchEngine(docs)
        self.assertEqual(engine.search('runs')[0]['id'],'0')
        self.assertEqual(engine.search('the and of'),[])
    def test_lecture_weight(self):
        engine=SearchEngine([],remove_stops=False,weighting='lecture')
        self.assertAlmostEqual(engine.weight(2,10,math.log(3)),0.2*math.log(3))
        self.assertEqual(engine.search('test'),[])

if __name__=='__main__': unittest.main()
