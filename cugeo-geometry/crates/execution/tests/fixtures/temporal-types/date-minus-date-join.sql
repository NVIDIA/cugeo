SELECT tt.id, tu.id, tt.dt - tu.dt FROM tt JOIN tu ON tt.id + 100 = tu.id
