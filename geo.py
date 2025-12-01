"""
Geometric visualization module for 2D linear programming problems.
Provides reusable functions to plot LP problems solved with PuLP.
"""

import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations


def line_intersection(line1, line2):
    """
    Find intersection of two lines given as (a, b, c) where ax + by = c
    
    Args:
        line1: tuple (a, b, c) for first line
        line2: tuple (a, b, c) for second line
    
    Returns:
        (x, y) intersection point or None if lines are parallel
    """
    a1, b1, c1 = line1
    a2, b2, c2 = line2
    
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-10:  # Parallel lines
        return None
    
    x = (c1 * b2 - c2 * b1) / det
    y = (a1 * c2 - a2 * c1) / det
    return (x, y)


def is_feasible(point, constraints, tol=1e-6):
    """
    Check if a point satisfies all constraints
    
    Args:
        point: (x, y) coordinates
        constraints: list of (a, b, c, sense) where ax + by sense c
        tol: numerical tolerance
    
    Returns:
        True if point satisfies all constraints, False otherwise
    """
    x, y = point
    for a, b, c, sense in constraints:
        val = a * x + b * y
        if sense == '>=':
            if val < c - tol:
                return False
        elif sense == '<=':
            if val > c + tol:
                return False
    return True


def find_corner_points(constraints):
    """
    Find all corner points of the feasible region
    
    Args:
        constraints: list of (a, b, c, sense) where ax + by sense c
    
    Returns:
        List of (x, y) corner points
    """
    # Convert constraints to equality form for intersection calculation
    lines = [(a, b, c) for a, b, c, _ in constraints]
    
    corners = []
    # Check all pairwise intersections
    for line1, line2 in combinations(lines, 2):
        point = line_intersection(line1, line2)
        if point is not None and is_feasible(point, constraints):
            # Avoid duplicates
            if not any(abs(p[0] - point[0]) < 1e-6 and abs(p[1] - point[1]) < 1e-6 for p in corners):
                corners.append(point)
    
    return corners


def plot_lp_problem(constraints, objective_coeffs, sense='min', x_bounds=(0, None), y_bounds=(0, None),
                    optimal_point=None, status="Optimal", xlim=(-0.5, 5), ylim=(-0.5, 8), 
                    title=None, show=True):
    """
    Plot a 2D linear programming problem with constraints, feasible region, and solution
    
    Args:
        constraints: list of (a, b, c, sense_str) where ax + by sense_str c
                    Example: [(1, 2, 10, '<='), (2, 1, 8, '<=')]
        objective_coeffs: (c1, c2) for objective function c1*x + c2*y
        sense: 'min' or 'max' for minimization or maximization
        x_bounds: (lower, upper) bounds for x variable, use None for unbounded
        y_bounds: (lower, upper) bounds for y variable, use None for unbounded
        optimal_point: (x, y) optimal solution point if exists, or None
        status: "Optimal", "Infeasible", or "Unbounded"
        xlim: (min, max) x-axis limits for plotting
        ylim: (min, max) y-axis limits for plotting
        title: Custom title for the plot, or None for default
        show: Whether to call plt.show() at the end
    
    Returns:
        (fig, ax) matplotlib figure and axes objects
    
    Example:
        >>> constraints = [(1, 1, 2, '>='), (2, 1, 3, '>=')]
        >>> plot_lp_problem(constraints, (-1, 1), 'min', optimal_point=(1, 1))
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    x_vals = np.linspace(xlim[0], xlim[1], 400)
    
    # Add bound constraints to the constraint list
    full_constraints = list(constraints)
    if x_bounds[0] is not None:
        full_constraints.append((1, 0, x_bounds[0], '>='))
    if y_bounds[0] is not None:
        full_constraints.append((0, 1, y_bounds[0], '>='))
    if x_bounds[1] is not None:
        full_constraints.append((1, 0, x_bounds[1], '<='))
    if y_bounds[1] is not None:
        full_constraints.append((0, 1, y_bounds[1], '<='))
    
    # Plot constraint lines
    colors = ['red', 'blue', 'purple', 'orange', 'brown', 'cyan', 'magenta']
    for i, (a, b, c, sense_str) in enumerate(constraints):
        if abs(b) > 1e-10:  # Not a vertical line
            y_line = (c - a * x_vals) / b
            label = f'{a:g}x + {b:g}y {"≥" if sense_str == ">=" else "≤"} {c:g}'
            ax.plot(x_vals, y_line, color=colors[i % len(colors)], linewidth=2, label=label)
        else:  # Vertical line
            x_line = c / a
            label = f'x {"≥" if sense_str == ">=" else "≤"} {c/a:g}'
            ax.axvline(x=x_line, color=colors[i % len(colors)], linewidth=2, label=label)
    
    # Plot bounds
    if x_bounds[0] is not None and x_bounds[0] > xlim[0]:
        ax.axvline(x=x_bounds[0], color='k', linestyle='-', linewidth=1)
    if y_bounds[0] is not None and y_bounds[0] > ylim[0]:
        ax.axhline(y=y_bounds[0], color='k', linestyle='-', linewidth=1)
    
    # Find and plot corner points
    corners = find_corner_points(full_constraints)
    
    if corners and status == "Optimal":
        # Shade feasible region using corner points
        corners_array = np.array(corners)
        # Sort corners by angle from centroid for proper polygon plotting
        centroid = corners_array.mean(axis=0)
        angles = np.arctan2(corners_array[:, 1] - centroid[1], 
                          corners_array[:, 0] - centroid[0])
        sorted_indices = np.argsort(angles)
        sorted_corners = corners_array[sorted_indices]
        
        ax.fill(sorted_corners[:, 0], sorted_corners[:, 1], 
               alpha=0.3, color='green', label='Feasible region')
        
        # Plot corner points with objective values
        c1, c2 = objective_coeffs
        for corner in corners:
            obj_val = c1 * corner[0] + c2 * corner[1]
            ax.plot(corner[0], corner[1], 'ko', markersize=8)
            ax.annotate(f'({corner[0]:.2f}, {corner[1]:.2f})\nObj={obj_val:.2f}', 
                       xy=corner, xytext=(10, 10), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                       fontsize=9)
    
    # Handle solution status
    if status == "Optimal" and optimal_point:
        x_opt, y_opt = optimal_point
        ax.plot(x_opt, y_opt, 'ro', markersize=12, 
               label=f'Optimal: ({x_opt:.2f}, {y_opt:.2f})')
        
        # Plot objective function line
        c1, c2 = objective_coeffs
        if abs(c2) > 1e-10:
            c_opt = c1 * x_opt + c2 * y_opt
            y_obj = (c_opt - c1 * x_vals) / c2
            ax.plot(x_vals, y_obj, 'g--', linewidth=2, 
                   label=f'Objective: {c1:g}x + {c2:g}y = {c_opt:.2f}')
            
            # Show direction with parallel lines
            direction = 1 if sense == 'max' else -1
            for offset in [direction * 0.5, direction * 1]:
                y_obj_other = ((c_opt + offset) - c1 * x_vals) / c2
                ax.plot(x_vals, y_obj_other, 'g:', linewidth=1, alpha=0.5)
        
        default_title = f'Linear Programming Problem - Optimal Solution\nObjective value: {c_opt:.2f}'
        ax.set_title(title if title else default_title)
        
    elif status == "Infeasible":
        default_title = 'Linear Programming Problem - Infeasible (No Solution)'
        ax.set_title(title if title else default_title)
        ax.text(np.mean(xlim), np.mean(ylim), 'NO FEASIBLE SOLUTION', fontsize=16, 
               bbox=dict(boxstyle='round', facecolor='red', alpha=0.5),
               ha='center')
        
    elif status == "Unbounded":
        default_title = 'Linear Programming Problem - Unbounded Solution'
        ax.set_title(title if title else default_title)
        ax.text(np.mean(xlim), np.mean(ylim), 'UNBOUNDED SOLUTION', fontsize=16,
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5),
               ha='center')
    else:
        ax.set_title(title if title else f'Linear Programming Problem - Status: {status}')
    
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    plt.tight_layout()
    
    if show:
        plt.show()
    
    return fig, ax


def plot_pulp_problem(prob, constraints, objective_coeffs, sense='min', 
                      x_var=None, y_var=None, x_bounds=(0, None), y_bounds=(0, None),
                      xlim=(-0.5, 5), ylim=(-0.5, 8), title=None, show=True):
    """
    Convenience function to plot a PuLP problem directly
    
    Args:
        prob: PuLP LpProblem object (should be solved)
        constraints: list of (a, b, c, sense_str) for constraint visualization
        objective_coeffs: (c1, c2) for objective function
        sense: 'min' or 'max'
        x_var: PuLP variable for x-axis (if None, uses first variable)
        y_var: PuLP variable for y-axis (if None, uses second variable)
        x_bounds: (lower, upper) bounds for x variable
        y_bounds: (lower, upper) bounds for y variable
        xlim: x-axis plot limits
        ylim: y-axis plot limits
        title: Custom title or None
        show: Whether to call plt.show()
    
    Returns:
        (fig, ax) matplotlib figure and axes objects
    
    Example:
        >>> prob = pulp.LpProblem("example", pulp.LpMinimize)
        >>> x = pulp.LpVariable("x", 0)
        >>> y = pulp.LpVariable("y", 0)
        >>> prob += x + y >= 2
        >>> prob += -x + y
        >>> prob.solve()
        >>> plot_pulp_problem(prob, [(1, 1, 2, '>=')], (-1, 1))
    """
    import pulp
    
    # Get variables if not specified
    if x_var is None or y_var is None:
        variables = list(prob.variables())
        if len(variables) < 2:
            raise ValueError("Problem must have at least 2 variables")
        x_var = x_var or variables[0]
        y_var = y_var or variables[1]
    
    # Get optimal point
    optimal_point = None
    if x_var.varValue is not None and y_var.varValue is not None:
        optimal_point = (x_var.varValue, y_var.varValue)
    
    # Get status
    status = pulp.LpStatus[prob.status]
    
    return plot_lp_problem(
        constraints=constraints,
        objective_coeffs=objective_coeffs,
        sense=sense,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        optimal_point=optimal_point,
        status=status,
        xlim=xlim,
        ylim=ylim,
        title=title,
        show=show
    )
