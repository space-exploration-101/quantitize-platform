"""Compare identical GT point identities; never silently intersect datasets."""
from collections import Counter
import math
from kpts_metrics import canonical_sha256, error_stats

def compare_predictions(left_summary,left_raw,right_summary,right_raw):
    if canonical_sha256(left_summary['evaluation_contract'])!=canonical_sha256(right_summary['evaluation_contract']):
        raise ValueError('Cannot compare different evaluation contracts')
    def index(raw):
        out={}
        for image in raw:
            for p in image['keypoint_records']:
                key=(image['image'],p['gt_index'],p['keypoint'])
                if key in out:raise ValueError('Duplicate GT identity')
                out[key]=p
        return out
    left,right=index(left_raw),index(right_raw)
    if left.keys()!=right.keys():raise ValueError('GT point identity sets differ')
    pairs=[]
    for key,a in left.items():
        b=right[key]
        if any(a[k]!=b[k] for k in ['class_id','visibility','gt_x','gt_y','eligible']):
            raise ValueError('GT content differs')
        pairs.append((a,b))
    def stats(rows):
        eligible=[(a,b) for a,b in rows if a['eligible']]
        common=[(a,b) for a,b in eligible if a['status']==b['status']=='valid']
        def rate(pred,radius=None):
            n=sum(p[pred]['status']=='valid' and (radius is None or p[pred]['l2_px']<=radius) for p in eligible)
            return n/len(eligible) if eligible else None
        drift=[math.hypot(a['pred_x']-b['pred_x'],a['pred_y']-b['pred_y']) for a,b in common]
        la=error_stats([a['l2_px'] for a,b in common]);rb=error_stats([b['l2_px'] for a,b in common])
        return {'gt_eligible_count':len(eligible),'common_valid_count':len(common),
                'excluded_state_transitions':dict(Counter(a['status']+' -> '+b['status'] for a,b in eligible if not a['status']==b['status']=='valid')),
                'coordinate_drift_l2':error_stats(drift),'common_gt_l2_before':la,'common_gt_l2_after':rb,
                'common_gt_mean_l2_change_px':rb['mean_px']-la['mean_px'] if common else None,
                'common_gt_p95_l2_change_px':rb['p95_px']-la['p95_px'] if common else None,
                'coverage_before':rate(0),'coverage_after':rate(1),
                'coverage_change_pp':100*(rate(1)-rate(0)) if eligible else None,
                'success_change_pp':{str(r)+'px':100*(rate(1,r)-rate(0,r)) if eligible else None for r in [1,2,5]}}
    point_comparisons=[{'image':a['image'],'gt_index':a['gt_index'],'keypoint':a['keypoint'],'class_id':a['class_id'],
                        'before_status':a['status'],'after_status':b['status'],
                        'coordinate_drift_l2_px':math.hypot(a['pred_x']-b['pred_x'],a['pred_y']-b['pred_y']) if a['status']==b['status']=='valid' else None}
                       for a,b in pairs]
    return {'status':'reported_thresholds_pending','business_acceptance':'not_assessed','point_comparisons':point_comparisons,
            'overall':stats(pairs),'per_keypoint':{k:stats([(a,b) for a,b in pairs if a['keypoint']==k]) for k in ['K1','K2']},
            'per_class':{str(c):stats([(a,b) for a,b in pairs if a['class_id']==c]) for c in range(left_summary['evaluation_contract']['nc'])}}
