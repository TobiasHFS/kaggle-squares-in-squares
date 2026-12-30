# Refining a layout

A layout is an array of square centres and rotation angles in radians. The contact solver adjusts the positions and angles while trying to shrink the enclosing square. The two move generators suggest new starting points. Check the result independently for overlaps and boundary violations.

Use NumPy and SciPy 1.16 or newer. From this directory, check the derivatives on a synthetic layout.

~~~sh
python -c "import contact; print(contact.check_jac())"
~~~

Use `contact.small_nlp` for small layouts and `large.solve_large` for larger ones. The wider experiments drew on [Sergio Fernández Rubio's packing research](https://github.com/GeiserX/squares-in-squares) and the Kaggle community. This folder contains no external packings or leaderboard files.
