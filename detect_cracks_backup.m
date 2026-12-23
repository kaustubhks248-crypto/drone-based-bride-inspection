
clc;
clear;
close all;

%% FOLDER PATHS
inputFolder = 'Input_Folder';
outputFolder = 'Output_Folder';

if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end

%% LOAD INPUT IMAGES
imds = imageDatastore(inputFolder, ...
    'IncludeSubfolders', true, ...
    'FileExtensions', {'.jpg','.jpeg','.png'});

numImages = numel(imds.Files);

% Store results
imageNames = strings(numImages,1);
crackPercent = zeros(numImages,1);
crackCount = zeros(numImages,1);


%% PROCESS EACH IMAGE USING SAM + CRACK DETECTION

for k = 1:numImages

    img = readimage(imds,k);

    % Ensure RGB image
    if size(img,3) == 1
        img = repmat(img,1,1,3);
    elseif size(img,3) == 4
        img = img(:,:,1:3);
    end

    % Generate SAM masks for this image
    [masks,scores] = imsegsam(img, ...
        ModelName="sam2-large", ...
        PointGridSize=[32 32], ...
        NumCropLevels=1, ...
        ScoreThreshold=0.8, ...
        MinObjectArea=500, ...
        ExecutionEnvironment="auto");

    % Select elongated horizontal bridge regions
    bestMask = false(size(img,1),size(img,2));
    bestScore = 0;

    for j = 1:masks.NumObjects

        candidate = false(size(img,1),size(img,2));
        candidate(masks.PixelIdxList{j}) = true;

        stats = regionprops(candidate,'Area','BoundingBox');

        if isempty(stats)
            continue;
        end

        box = stats(1).BoundingBox;
        widthRatio = box(3)/size(img,2);
        heightRatio = box(4)/size(img,1);
        aspectRatio = box(3)/max(box(4),1);

        % Prefer long horizontal regions
        if widthRatio > 0.25 && aspectRatio > 2 && heightRatio < 0.7
            score = stats(1).Area * aspectRatio;

            if score > bestScore
                bestScore = score;
                bestMask = candidate;
            end
        end
    end

    % Stop if SAM did not find a suitable bridge
    if ~any(bestMask(:))
        warning('No suitable bridge mask found in image %d',k);
        continue;
    end

    % Restrict crack detection to bridge pixels
    
%% IMPROVED CRACK DETECTION

% Convert image to grayscale
grayImg = im2double(rgb2gray(img));

% Smooth image while preserving major crack structures
filteredImg = imgaussfilt(grayImg, 0.8);

% Enhance dark, thin crack-like structures
se = strel('disk', 8);
bottomHat = imbothat(filteredImg, se);

% Estimate local concrete brightness
localBackground = imgaussfilt(filteredImg, 12);

% Measure how much darker each pixel is than its surroundings
darkContrast = localBackground - filteredImg;

% Adaptive threshold for dark line enhancement
T = adaptthresh(bottomHat, 0.42, ...
    'NeighborhoodSize', [61 61], ...
    'ForegroundPolarity', 'bright');

crackMask = imbinarize(bottomHat, T);

% Keep only pixels with sufficient dark contrast
crackMask = crackMask & (darkContrast > 0.075);

% Restrict detection to the inner bridge region
innerMask = imerode(bestMask, strel('disk', 40));
crackMask = crackMask & innerMask;

% Remove small noise
crackMask = bwareaopen(crackMask, 12);

% Analyse connected crack-like regions
CC = bwconncomp(crackMask, 8);
stats = regionprops(CC, 'Area', ...
    'MajorAxisLength', 'MinorAxisLength', 'Eccentricity');

cleanMask = false(size(crackMask));

% Retain elongated, thin structures
for j = 1:CC.NumObjects

    majorLength = stats(j).MajorAxisLength;
    minorLength = max(stats(j).MinorAxisLength, 1);

    aspectRatio = majorLength / minorLength;

    if stats(j).Area >= 15 && ...
       majorLength >= 30 && ...
       stats(j).Eccentricity >= 0.90 && ...
       aspectRatio >= 3.5

        cleanMask(CC.PixelIdxList{j}) = true;

    end
end

crackMask = cleanMask;



    % Calculate crack measurements
    stats = regionprops(crackMask,'Area');
    crackCount(k) = numel(stats);

    crackPercent(k) = ...
        100 * nnz(crackMask) / max(nnz(bestMask),1);

    % Mark detected cracks in red
    resultImg = imoverlay(img,crackMask,[1 0 0]);

    % Save output
    [~,name,~] = fileparts(imds.Files{k});
    imageNames(k) = string(name);

    outputName = fullfile(outputFolder,['marked_' name '.jpg']);
    imwrite(resultImg,outputName);

    fprintf('Processed image %d of %d\n',k,numImages);

end


%% SAVE CSV RESULTS
results = table(imageNames,crackCount,crackPercent);

csvFile = fullfile(outputFolder,'results.csv');

writetable(results,csvFile);

disp('Crack detection completed.');


%% GENERATE HTML INSPECTION REPORT

htmlFile = fullfile(outputFolder,'inspection_report.html');
fid = fopen(htmlFile,'w');

if fid == -1
    error('Unable to create inspection report.');
end

fprintf(fid,'<!DOCTYPE html><html><head>');
fprintf(fid,'<title>Bridge Inspection Report</title>');

fprintf(fid,['<style>' ...
'body{font-family:Arial;background:#f3f5f8;padding:25px;color:#222;}' ...
'h1{text-align:center;color:#17365d;}' ...
'.summary{background:white;padding:20px;border-radius:10px;margin-bottom:25px;}' ...
'table{width:100%%;border-collapse:collapse;background:white;}' ...
'th,td{padding:14px;border:1px solid #ccc;text-align:left;}' ...
'th{background:#17365d;color:white;}' ...
'button{background:#1769aa;color:white;border:0;padding:9px 16px;border-radius:5px;cursor:pointer;}' ...
'button:hover{background:#0d4778;}' ...
'.yes{color:#c0392b;font-weight:bold;}' ...
'.no{color:green;font-weight:bold;}' ...
'.modal{display:none;position:fixed;z-index:10;left:0;top:0;width:100%%;height:100%%;background:rgba(0,0,0,.65);}' ...
'.modal-content{background:white;margin:5%% auto;padding:25px;width:75%%;max-height:80%%;overflow:auto;border-radius:10px;}' ...
'.modal img{width:100%%;max-width:750px;display:block;margin:15px auto;border-radius:8px;}' ...
'.close{float:right;font-size:28px;cursor:pointer;color:#555;}' ...
'</style></head><body>']);

fprintf(fid,'<h1>BRIDGE INSPECTION DASHBOARD</h1>');

fprintf(fid,'<div class="summary">');
fprintf(fid,'<h2>Inspection Summary</h2>');
fprintf(fid,'<p>Total images processed: %d</p>',numImages);
fprintf(fid,'<p>Average detected crack area: %.2f%%</p>',mean(crackPercent));
fprintf(fid,'</div>');

fprintf(fid,'<h2>Image-wise Inspection Results</h2>');

fprintf(fid,'<table>');
fprintf(fid,'<tr><th>Name of the image</th>');
fprintf(fid,'<th>Crack Detected</th>');
fprintf(fid,'<th>Crack Details</th></tr>');

for k = 1:numImages

    name = char(imageNames(k));
    imageFile = ['marked_' name '.jpg'];

    if isempty(name)
        name = ['Image ' num2str(k)];
        imageFile = '';
    end

    if crackCount(k) > 0
        detection = 'Yes';
        statusClass = 'yes';
    else
        detection = 'No';
        statusClass = 'no';
    end

    fprintf(fid,'<tr>');
    fprintf(fid,'<td>%s</td>',name);
    fprintf(fid,'<td class="%s">%s</td>',statusClass,detection);

    if crackCount(k) > 0 && isfile(fullfile(outputFolder,imageFile))
    fprintf(fid,['<td><button onclick="openDetails(''%d'')">' ...
        'View Details</button></td>'],k);
else
    fprintf(fid,'<td>N/A</td>');
end

    fprintf(fid,'</tr>');
end

fprintf(fid,'</table>');

%% CREATE POP-UP DETAILS FOR EACH IMAGE

for k = 1:numImages

    name = char(imageNames(k));
    imageFile = ['marked_' name '.jpg'];

    if isempty(name) || ~isfile(fullfile(outputFolder,imageFile))
        continue;
    end

    if crackPercent(k) < 1
        severity = 'Low detected crack area';
    elseif crackPercent(k) < 3
        severity = 'Moderate detected crack area';
    else
        severity = 'High detected crack area';
    end

    fprintf(fid,'<div class="modal" id="modal%d">',k);
    fprintf(fid,'<div class="modal-content">');

    fprintf(fid,['<span class="close" ' ...
        'onclick="closeDetails(''%d'')">&times;</span>'],k);

    fprintf(fid,'<h2>Inspection Details: %s</h2>',name);

    fprintf(fid,'<img src="%s">',imageFile);

    fprintf(fid,'<h3>Detection Results</h3>');

    fprintf(fid,'<p><b>Crack regions detected:</b> %d</p>',crackCount(k));

    fprintf(fid,'<p><b>Detected crack area:</b> %.2f%%</p>',crackPercent(k));

    fprintf(fid,'<h3>%s</h3>',severity);

    fprintf(fid,['<p>Note: This is an image-based screening result, ' ...
        'not a structural safety assessment.</p>']);

    fprintf(fid,'</div></div>');
end

%% JAVASCRIPT FOR POP-UP

fprintf(fid,'<script>');

fprintf(fid,['function openDetails(k){' ...
    'document.getElementById("modal"+k).style.display="block";}']);

fprintf(fid,['function closeDetails(k){' ...
    'document.getElementById("modal"+k).style.display="none";}']);

fprintf(fid,['window.onclick=function(event){' ...
    'if(event.target.className==="modal"){' ...
    'event.target.style.display="none";}};']);

fprintf(fid,'</script>');

fprintf(fid,'</body></html>');

fclose(fid);

%% OPEN INSPECTION WEBPAGE

web(htmlFile,'-browser');

disp('Inspection webpage generated successfully.');
