MAT arrays retain [frame,v,u] order. MATLAB example:
A=load("algorithm_input/A.mat");
im=squeeze(A.images(1,:,:));
imagesc(im,[100 610]); axis image; colormap gray;
Coordinates in truth remain ZERO-based pixel centers; MATLAB array indices are ONE-based.
