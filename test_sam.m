
clc;
clear;
close all;

% Read first image from input folder
inputFolder = 'Input_Folder';

imds = imageDatastore(inputFolder, ...
    'FileExtensions', {'.jpg','.jpeg','.png'});

I = readimage(imds,1);

% Ensure RGB image
if size(I,3) == 1
    I = repmat(I,1,1,3);
end

% Generate object masks using SAM
[masks,scores] = imsegsam(I, ...
    ModelName="sam2-large", ...
    PointGridSize=[32 32], ...
    NumCropLevels=1, ...
    ScoreThreshold=0.8, ...
    MinObjectArea=500, ...
    ExecutionEnvironment="auto");

% Display original image
figure;
imshow(I);
title('Original Bridge Image');

% Display SAM segmentation results
figure;
imshow(I);
hold on;

for k = 1:masks.NumObjects
    currentMask = false(size(I,1),size(I,2));
    currentMask(masks.PixelIdxList{k}) = true;

    boundary = bwboundaries(currentMask);
    for j = 1:numel(boundary)
        plot(boundary{j}(:,2),boundary{j}(:,1), ...
            'LineWidth',1.5,'Color','g');
    end
end

title('SAM Bridge Image Segmentation');
hold off;

disp("Number of objects detected:");
disp(masks.NumObjects);

disp("Confidence scores:");
disp(scores);
