"""Prespecified development selection and learning-curve safeguards."""
def overfit(curve):
    """Return first checkpoint with two training gains and development declines."""
    best=curve[0][2]
    previous=curve[0][1]
    streak=0
    for step,train,dev in curve[1:]:
        streak=streak+1 if train>previous and best-dev>=.02-1e-12 else 0
        if streak>=2:return step
        best=max(best,dev)
        previous=train
    return None

def stalled(curve):
    anchor=curve[0][2]
    count=0
    for step,_,dev in curve[1:]:
        if dev-anchor>=.005-1e-12:
            anchor,count=dev,0
        else:
            count+=1
        if count>=2:return step
    return None

def decision(delta, macro_delta, improved, leave_one_out, class_drop, overfit_step, complete):
    return dict(
        complete=complete,
        micro=delta is not None and delta>=.01-1e-12,
        macro=macro_delta is not None and macro_delta>=-.01-1e-12,
        families=improved>=4,
        loo=len(leave_one_out)==6 and all(x>=-1e-12 for x in leave_one_out),
        class_protection=not class_drop,
        overfit_clear=overfit_step is None,
    )
