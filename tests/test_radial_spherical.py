import pytest
from firedrake import (
    IntervalMesh, SpatialCoordinate, as_vector, assemble, dx, errornorm,
)

from echemfem import EchemSolver


class RadialSphericalSolver(EchemSolver):
    def __init__(self, family="CG"):
        mesh = IntervalMesh(8, 1.0, 2.0)
        r, = SpatialCoordinate(mesh)
        self.exact = (r,)
        super().__init__(
            [{"name": "C", "bulk": self.exact[0],
              "diffusion coefficient": 1.0}],
            {"flow": ["diffusion"],
             "bulk reaction": lambda C: (-2 / r,)},
            mesh,
            family=family,
            coordinates="spherical",
        )
        self.save_solutions = False

    def set_boundary_markers(self):
        self.boundary_markers = {"bulk dirichlet": (1, 2)}


def test_radial_spherical_divergence():
    solver = RadialSphericalSolver()
    r, = SpatialCoordinate(solver.mesh)
    error = solver.div(as_vector((r**2,))) - 4 * r
    assert assemble(error**2 * dx(domain=solver.mesh, degree=10)) < 1e-24


@pytest.mark.parametrize("family", ("CG", "DG"))
def test_radial_spherical_diffusion_solve(family):
    solver = RadialSphericalSolver(family=family)
    solver.setup_solver()
    solver.solve()
    assert errornorm(solver.exact[0], solver.u.subfunctions[0]) < 1e-10
