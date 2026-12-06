from install_stack_bowls_replay27 import patch


patch('preours/stack_bowls/embodied.py',[
    ('''    for tag in ('contact','equality','actuator'):
        root.remove(root.find(tag))
''','''    for tag in ('contact','actuator'):
        root.remove(root.find(tag))
    equality = root.find('equality')
    for node in list(equality):
        if node.get('name')!='adhesive_lower_bowl':
            equality.remove(node)
'''),
])
patch('preours/stack_bowls/experiment.py',[
    ("*opts,*(['--video'] if key in ('axis_xy/fixed','humanego/fixed','ours_rgbd/fixed') else []),",
     """*opts,*(['--match-success-replay'] if getattr(self,'eval_phase',None)=='full_eval' else []),
                             *(['--video'] if key in ('axis_xy/fixed','humanego/fixed','ours_rgbd/fixed') else []),"""),
    ('        eval_root=self.out/\'evaluation\'\n',
     '''        eval_root=self.out/'evaluation'
        # Report the experiment coverage even while the remaining cells are running.
        write(self.out/'evaluation_plan.json',dict(total_cells=len(cases),
              cells=[dict(case=key,trials=stop-first,first_trial=first,stop_trial=stop)
                     for key,checkpoint,variant,layout,condition,opts,first,stop in cases]))
'''),
])
