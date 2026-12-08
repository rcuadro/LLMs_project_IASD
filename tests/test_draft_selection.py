import unittest
from experiments.draft_selection.run import conditions,summarize

class SelectionTests(unittest.TestCase):
    def test_schedule_and_tie_rule(self):
        methods=conditions();self.assertEqual(len(methods),34)
        self.assertEqual(sum(m['gamma'] is None for m in methods),2)
        docs=[{'id':str(i)} for i in range(3)]
        rows=[]
        for doc in docs:
            for method in methods:
                seconds=1. if method['size'] is None else (.8 if method['size']=='14M' else .81)
                rows.append(dict(**method,doc_id=doc['id'],repetition=0,seconds=seconds))
        overlap=[{'overlap':{'14M_D':.4,'14M_C':.4,'16M_D':.5,'16M_C':.5}}]
        result=summarize(rows,docs,1,overlap)
        self.assertEqual(result['selected_size'],'16M')
        for r in rows:
            if r['size']=='16M':r['seconds']=.95
        self.assertEqual(summarize(rows,docs,1,overlap)['selected_size'],'14M')
        self.assertTrue(all(x['gamma']==1 for x in result['selected_gammas']['16M']))

if __name__=='__main__':unittest.main()
