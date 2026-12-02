from itertools import product
import numpy as np
import pytest
from sklearn.metrics import mutual_info_score
from pool_ensemble.information import mutual_information,encode_inputs,python_scores,TIE_TOL
from pool_ensemble.native_mi import native_scores,actual_threads
from pool_ensemble.selection import select
from pool_ensemble.data import load_data

# Joint categorical states legitimately outnumber n/2 in the sklearn oracle.
# This warning is about a generic target-type heuristic, not an MI error.
pytestmark=pytest.mark.filterwarnings('ignore:The number of unique classes is greater than 50%:UserWarning')

def reference(p,y,budgets,criterion):
    selected=[];out={}
    for size in range(1,max(budgets)+1):
        scored=[]
        for j in range(len(p)):
            if j in selected:continue
            relevance=mutual_info_score(p[j],y)
            if not selected:value=relevance
            elif criterion=='mrmr':value=relevance-np.mean([mutual_info_score(p[j],p[l]) for l in selected])
            elif criterion=='jmi':
                values=[]
                for l in selected:
                    _,state=np.unique(np.column_stack((p[j],p[l])),axis=0,return_inverse=True)
                    values.append(mutual_info_score(state,y))
                value=np.mean(values)
            else:
                _,state=np.unique(p[selected+[j]].T,axis=0,return_inverse=True)
                value=mutual_info_score(state,y)
            scored.append((value,j))
        maximum=max(value for value,j in scored)
        chosen=min(j for value,j in scored if value>=maximum-TIE_TOL)
        selected.append(chosen)
        if size in budgets:out[size]=np.sort(selected)
    return out

@pytest.mark.parametrize('classes',[2,3,7])
@pytest.mark.parametrize('seed',[1,2,3])
def test_information_criteria_against_sklearn_reference(classes,seed):
    rng=np.random.default_rng(seed)
    p=rng.integers(classes,size=(8,41),dtype=np.int32)
    y=rng.integers(classes,size=41,dtype=np.int32)
    budgets=[1,3,5,7]
    for criterion,methods in [('mrmr',['mrmr']),('jmi',['jmi_naive','jmi','jmi_cpp','jmi_omp2','jmi_omp4']),('joint',['joint_mi'])]:
        expected=reference(p,y,budgets,criterion)
        for method in methods:
            result=select(p,y,budgets,method)
            for k,ids in expected.items():np.testing.assert_array_equal(result.subsets[k],ids)

@pytest.mark.parametrize('classes',[2,7,26])
def test_native_scores_match_numpy_and_thread_count(classes):
    rng=np.random.default_rng(classes)
    p=rng.integers(classes,size=(11,91),dtype=np.int32)
    y=rng.integers(classes,size=91,dtype=np.int32)
    p,y,c,cy=encode_inputs(p,y);ids=np.array([0,2,4,7],dtype=np.int32)
    for threads in [1,2,4]:
        assert actual_threads(threads)==threads
        for metric in ['relevance','redundancy','joint_pair']:
            expected=python_scores(p,y,ids,1,metric,c,cy)
            np.testing.assert_allclose(native_scores(p,y,ids,1,metric,c,cy,threads),expected,atol=1e-12,rtol=1e-12)

def test_xor_complementary_prediction_and_singletons():
    bits=np.array(list(product([0,1],repeat=3))).T
    p=bits[[0,2,1]];y=bits[0]^bits[1]
    for method in ['jmi','jmi_cpp','joint_mi']:
        assert select(p,y,[1,2],method).subsets[2].tolist()==[0,2]
    assert select(p,y,[1,2],'mrmr').subsets[2].tolist()==[0,1]
    labels=np.array([0,1,0,1,1,0])
    assert mutual_information(np.arange(6),labels)==pytest.approx(mutual_info_score(labels,labels))

def test_joint_state_compression_and_redundancy():
    rng=np.random.default_rng(8)
    p=rng.integers(7,size=(12,100),dtype=np.int32)
    y=rng.integers(7,size=100,dtype=np.int32)
    result=select(p,y,[1,5,11],'joint_mi')
    assert all(row['joint_states']<=100 for row in result.trace)
    assert result.trace[-1]['entropy_fraction']==pytest.approx(1)
    constant=np.zeros_like(y)
    assert mutual_information(p[0],constant)==pytest.approx(0)

def test_dry_bean_verified_shape():
    x,y=load_data('dry_bean')
    assert x.shape==(13611,16) and len(np.unique(y))==7
    assert np.isfinite(x).all()
