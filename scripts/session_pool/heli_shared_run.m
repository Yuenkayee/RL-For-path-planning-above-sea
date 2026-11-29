function heli_shared_run(workdir, statement)
if bdIsLoaded('HELI_CONT_V_NED')
    error('Close HELI_CONT_V_NED before using this dedicated session');
end
previousDir = pwd;
previousPath = path;
cleanup = onCleanup(@() restore(previousDir,previousPath));
cd(workdir);
eval(statement);
end

function restore(previousDir,previousPath)
if bdIsLoaded('HELI_CONT_V_NED'), close_system('HELI_CONT_V_NED',0); end
clear global heliLink
cd(previousDir);
path(previousPath);
end
