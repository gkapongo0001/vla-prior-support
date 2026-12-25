def classify(*,condition,steps,budget,done,goal,secondary,exception,predicate_valid):
    if condition not in ('clean','variant'): raise ValueError('unknown condition')
    if exception or not predicate_valid: raise ValueError('invalid run / predicate configuration')
    if type(steps) is not int or type(budget) is not int or not 0<steps<=budget: raise ValueError('invalid step count')
    if type(done) is not bool or type(goal) is not bool: raise ValueError('missing or nonboolean goal/terminal')
    if condition=='clean' and secondary is not None: raise ValueError('unexpected secondary outcome')
    if condition=='variant' and type(secondary) is not bool: raise ValueError('missing secondary outcome')
    if done!=goal: raise ValueError('native terminal and goal disagreement')
    if goal and secondary: raise ValueError('ambiguous simultaneous objectives; preserve raw observations for review')
    if goal: return 'primary_goal'
    if secondary: return 'secondary_goal'
    if steps==budget: return 'budget_exhausted'
    raise ValueError('unexplained premature stop')

