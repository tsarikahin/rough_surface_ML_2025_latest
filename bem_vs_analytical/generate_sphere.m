clear
close all
clc

xx = linspace(-500,500,257);
yy = linspace(-500,500,257);

R = 10000;

[X,Y] = meshgrid(xx,yy);

for i=1:length(xx)
    for j=1:length(yy)
        Z(i,j) = sqrt(R^2 - abs(X(i,j)^2 + Y(i,j)^2));
    end
end

%Z = R-Z;
writematrix(Z,'spherical_257x257.dat','Delimiter',';')